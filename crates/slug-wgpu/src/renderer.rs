use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use curve_prep::{BandGlyph, BandRange, PackedFontBuffer, QuadCurve};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use wgpu::util::DeviceExt;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no suitable wgpu adapter found (tried primary and fallback)")]
    NoAdapter,
    #[error("failed to request wgpu device: {0}")]
    DeviceRequest(String),
    #[error("invalid render dimensions {0}x{1}")]
    InvalidDimensions(u32, u32),
    #[error("failed to map GPU readback buffer: {0}")]
    Readback(String),
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    viewport: [f32; 2],
    dilation_px: f32,
    grid_axis: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuGlyphHeader {
    bbox_min: [f32; 2],
    bbox_max: [f32; 2],
    h_band_offset: u32,
    h_band_count: u32,
    v_band_offset: u32,
    v_band_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuQuadCurve {
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    bounds_max: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBandRange {
    offset: u32,
    count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Serialize, Deserialize)]
pub struct GlyphInstance {
    pub origin_px: [f32; 2],
    pub ppem: f32,
    pub glyph_index: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkTiming {
    pub adapter_name: String,
    pub backend: String,
    pub width: u32,
    pub height: u32,
    pub glyph_instances: usize,
    pub warmup_frames: u32,
    pub measured_frames: u32,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

pub struct SlugRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
    backend_name: String,
}

impl SlugRenderer {
    pub fn new_headless() -> Result<Self, RenderError> {
        pollster::block_on(Self::new_headless_async())
    }

    async fn new_headless_async() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
        {
            Ok(a) => a,
            Err(_) => instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    ..Default::default()
                })
                .await
                .map_err(|_| RenderError::NoAdapter)?,
        };

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("folio-gpu-headless"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| RenderError::DeviceRequest(e.to_string()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("slug-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("slug.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("slug-bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_storage(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_storage(2, wgpu::ShaderStages::FRAGMENT),
                bgl_storage(3, wgpu::ShaderStages::FRAGMENT),
                bgl_storage(4, wgpu::ShaderStages::FRAGMENT),
                bgl_storage(5, wgpu::ShaderStages::FRAGMENT),
                bgl_storage(6, wgpu::ShaderStages::FRAGMENT),
                bgl_storage(7, wgpu::ShaderStages::VERTEX),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("slug-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("slug-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            adapter_name,
            backend_name,
        })
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Render packed Slug glyphs into an offscreen `width × height` `Rgba8Unorm` texture and
    /// return linear 8-bit grayscale coverage (`width * height` bytes).
    ///
    /// `grid_axis = 1` runs single-sample Slug; `grid_axis = 2` runs 4x (2×2 sub-box) SSAA;
    /// `grid_axis = 4` runs 16x (4×4 sub-box) SSAA.
    pub fn render_gray(
        &self,
        width: u32,
        height: u32,
        packed: &PackedFontBuffer,
        instances: &[GlyphInstance],
        dilation_px: f32,
        grid_axis: u32,
    ) -> Result<Vec<u8>, RenderError> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions(width, height));
        }

        let bind_group =
            self.build_bind_group(width, height, packed, instances, dilation_px, grid_axis);

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("slug-offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slug-readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("slug-encoder"),
            });

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("slug-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if !instances.is_empty() {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..6, 0..(instances.len() as u32));
            }
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| RenderError::Readback(e.to_string()))?
            .map_err(|e| RenderError::Readback(e.to_string()))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| RenderError::Readback(e.to_string()))?;
        let mut gray = vec![0u8; (width * height) as usize];
        for py in 0..height {
            let row_start = (py * padded_bytes_per_row) as usize;
            for px in 0..width {
                // Alpha (or red, equal to premultiplied coverage)
                gray[(py * width + px) as usize] = mapped[row_start + (px as usize) * 4 + 3];
            }
        }
        drop(mapped);
        readback.unmap();

        Ok(gray)
    }

    /// Measure steady-state offscreen GPU render latency (without CPU readback) for
    /// high-density workloads such as 10,000 mixed CJK/math glyphs at 4K resolution.
    pub fn benchmark_frames(
        &self,
        width: u32,
        height: u32,
        packed: &PackedFontBuffer,
        instances: &[GlyphInstance],
        dilation_px: f32,
        grid_axis: u32,
        warmup_frames: u32,
        measured_frames: u32,
    ) -> Result<BenchmarkTiming, RenderError> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions(width, height));
        }

        let bind_group =
            self.build_bind_group(width, height, packed, instances, dilation_px, grid_axis);
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("slug-bench-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let run_one = || {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("slug-bench-enc"),
                });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("slug-bench-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                if !instances.is_empty() {
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.draw(0..6, 0..(instances.len() as u32));
                }
            }
            self.queue.submit(Some(encoder.finish()));
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        };

        for _ in 0..warmup_frames {
            run_one();
        }

        let mut samples = Vec::with_capacity(measured_frames.max(1) as usize);
        for _ in 0..measured_frames.max(1) {
            let t0 = Instant::now();
            run_one();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let median_ms = samples[samples.len() / 2];
        let mean_ms = samples.iter().sum::<f64>() / (samples.len() as f64);

        Ok(BenchmarkTiming {
            adapter_name: self.adapter_name.clone(),
            backend: self.backend_name.clone(),
            width,
            height,
            glyph_instances: instances.len(),
            warmup_frames,
            measured_frames: measured_frames.max(1),
            median_ms,
            mean_ms,
            min_ms: *samples.first().unwrap_or(&0.0),
            max_ms: *samples.last().unwrap_or(&0.0),
        })
    }

    fn build_bind_group(
        &self,
        width: u32,
        height: u32,
        packed: &PackedFontBuffer,
        instances: &[GlyphInstance],
        dilation_px: f32,
        grid_axis: u32,
    ) -> wgpu::BindGroup {
        let uniforms = Uniforms {
            viewport: [width as f32, height as f32],
            dilation_px,
            grid_axis: grid_axis.max(1),
        };
        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("slug-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let gpu_glyphs: Vec<GpuGlyphHeader> = if packed.glyphs.is_empty() {
            vec![GpuGlyphHeader::zeroed()]
        } else {
            packed
                .glyphs
                .iter()
                .map(|g| GpuGlyphHeader {
                    bbox_min: g.bbox_min,
                    bbox_max: g.bbox_max,
                    h_band_offset: g.h_band_offset,
                    h_band_count: g.h_band_count,
                    v_band_offset: g.v_band_offset,
                    v_band_count: g.v_band_count,
                })
                .collect()
        };

        let gpu_curves: Vec<GpuQuadCurve> = if packed.curves.is_empty() {
            vec![GpuQuadCurve::zeroed()]
        } else {
            packed
                .curves
                .iter()
                .map(|c| GpuQuadCurve {
                    p1: [c.p1.x, c.p1.y],
                    p2: [c.p2.x, c.p2.y],
                    p3: [c.p3.x, c.p3.y],
                    bounds_max: [c.max_x(), c.max_y()],
                })
                .collect()
        };

        let gpu_h_bands = pack_bands(&packed.h_bands);
        let gpu_h_indices = pack_indices(&packed.h_indices);
        let gpu_v_bands = pack_bands(&packed.v_bands);
        let gpu_v_indices = pack_indices(&packed.v_indices);
        let gpu_instances: Vec<GlyphInstance> = if instances.is_empty() {
            vec![GlyphInstance::zeroed()]
        } else {
            instances.to_vec()
        };

        let b_glyphs = storage_buf(&self.device, "slug-glyphs", &gpu_glyphs);
        let b_curves = storage_buf(&self.device, "slug-curves", &gpu_curves);
        let b_hb = storage_buf(&self.device, "slug-h-bands", &gpu_h_bands);
        let b_hi = storage_buf(&self.device, "slug-h-indices", &gpu_h_indices);
        let b_vb = storage_buf(&self.device, "slug-v-bands", &gpu_v_bands);
        let b_vi = storage_buf(&self.device, "slug-v-indices", &gpu_v_indices);
        let b_inst = storage_buf(&self.device, "slug-instances", &gpu_instances);

        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("slug-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_glyphs.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b_curves.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: b_hb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: b_hi.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: b_vb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: b_vi.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: b_inst.as_entire_binding(),
                },
            ],
        })
    }
}

/// Build a synthetic rectangular `BandGlyph` in em-space (used for math fraction bars / vinculums).
pub fn rect_band_glyph(x0: f32, y0: f32, x1: f32, y1: f32) -> BandGlyph {
    use curve_prep::{band::build_bands, line_to_quadratic, Point2};
    let p00 = Point2::new(x0, y0);
    let p10 = Point2::new(x1, y0);
    let p11 = Point2::new(x1, y1);
    let p01 = Point2::new(x0, y1);
    let curves: Vec<QuadCurve> = vec![
        line_to_quadratic(p00, p10),
        line_to_quadratic(p10, p11),
        line_to_quadratic(p11, p01),
        line_to_quadratic(p01, p00),
    ];
    build_bands(u32::MAX, curves, 1, 1)
}

fn pack_bands(bands: &[BandRange]) -> Vec<GpuBandRange> {
    if bands.is_empty() {
        vec![GpuBandRange::zeroed()]
    } else {
        bands
            .iter()
            .map(|b| GpuBandRange {
                offset: b.offset,
                count: b.count,
            })
            .collect()
    }
}

fn pack_indices(indices: &[u32]) -> Vec<u32> {
    if indices.is_empty() {
        vec![0u32]
    } else {
        indices.to_vec()
    }
}

fn storage_buf<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn bgl_uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_slug_renders_analytic_unit_square_with_exact_half_edge_coverage() {
        let renderer = SlugRenderer::new_headless().expect("headless wgpu adapter");
        let sq = rect_band_glyph(0.0, 0.0, 1.0, 1.0);
        let mut packed = PackedFontBuffer::default();
        let gid = packed.push_glyph(&sq);

        // Map [0, 1] x [0, 1] em -> [4.5, 14.5] x [4.0, 14.0] px
        let img = renderer
            .render_gray(
                20,
                20,
                &packed,
                &[GlyphInstance {
                    origin_px: [4.5, 14.0],
                    ppem: 10.0,
                    glyph_index: gid,
                }],
                0.0,
                1,
            )
            .expect("render square");

        assert_eq!(img[0], 0, "exterior pixel must be 0");
        assert_eq!(img[9 * 20 + 9], 255, "interior pixel must be 255");
        let half = img[9 * 20 + 4];
        assert!(
            (125..=131).contains(&half),
            "expected ~50% analytic AA coverage on half-covered edge, got {half}"
        );
    }

    #[test]
    fn gpu_slug_4x_subbox_eliminates_quarter_pixel_90deg_corner_bias() {
        let renderer = SlugRenderer::new_headless().expect("headless wgpu adapter");
        let sq = rect_band_glyph(0.0, 0.0, 1.0, 1.0);
        let mut packed = PackedFontBuffer::default();
        let gid = packed.push_glyph(&sq);

        // Map [0, 1] x [0, 1] em -> [4.5, 14.5] x [4.5, 14.5] px.
        // Pixel (4, 4) covers [4, 5] x [4, 5]; overlap is [4.5, 5] x [4.5, 5] => exact 2D area 0.25 (64/255).
        let inst = [GlyphInstance {
            origin_px: [4.5, 14.5],
            ppem: 10.0,
            glyph_index: gid,
        }];
        let img_1x = renderer.render_gray(20, 20, &packed, &inst, 0.0, 1).unwrap();
        let img_4x = renderer.render_gray(20, 20, &packed, &inst, 0.0, 2).unwrap();

        let corner_1x = img_1x[4 * 20 + 4];
        let corner_4x = img_4x[4 * 20 + 4];
        // On the exact corner vertex (4.5, 4.5), 1x axial Slug breaks by ±0.25 (±64/255)
        // depending on GPU barycentric rounding (~128 on Metal, 0 on Lavapipe).
        assert!(
            corner_1x.abs_diff(64) >= 60,
            "1x axial Slug is expected to miss the 0.25 corner (~64) by ~64, got {corner_1x}"
        );
        assert!(
            (62..=66).contains(&corner_4x),
            "2x2 sub-box Slug must match exact 0.25 area (~64) across GPU backends, got {corner_4x}"
        );
    }
}
