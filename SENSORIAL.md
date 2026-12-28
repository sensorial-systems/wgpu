# sensorial's wgpu

The `sensorial` branch is wgpu as sensorial's workspaces build it: gfx-rs/wgpu's
`trunk` with our changes on top. Every workspace that draws with prism
patches crates.io's wgpu crates to this checkout, all of them, since they
depend on one another by path:

```toml
[patch.crates-io]
naga = { path = "<path to systems>/wgpu/naga" }
naga-types = { path = "<path to systems>/wgpu/naga-types" }
wgpu = { path = "<path to systems>/wgpu/wgpu" }
wgpu-core = { path = "<path to systems>/wgpu/wgpu-core" }
wgpu-core-deps-apple = { path = "<path to systems>/wgpu/wgpu-core/platform-deps/apple" }
wgpu-core-deps-emscripten = { path = "<path to systems>/wgpu/wgpu-core/platform-deps/emscripten" }
wgpu-core-deps-wasm = { path = "<path to systems>/wgpu/wgpu-core/platform-deps/wasm" }
wgpu-core-deps-linux-android-bsd = { path = "<path to systems>/wgpu/wgpu-core/platform-deps/linux-android-bsd" }
wgpu-core-deps-windows = { path = "<path to systems>/wgpu/wgpu-core/platform-deps/windows" }
wgpu-hal = { path = "<path to systems>/wgpu/wgpu-hal" }
wgpu-naga-bridge = { path = "<path to systems>/wgpu/wgpu-naga-bridge" }
wgpu-types = { path = "<path to systems>/wgpu/wgpu-types" }
```

A `[patch]` only applies from the workspace being built, never through a
dependency, so each workspace needs those lines itself. Trunk's crates are
versioned 30.0.0, which every workspace's wgpu 30 requirement takes.

`upstream` is gfx-rs/wgpu. Changes worth having there go to it as pull
requests against `trunk`; keep them as separate commits here so they can.
`sensorial-v30` is the branch this one replaced: v30.0.1 with the same
changes, kept for reference.

## Changes

- **Ray tracing pipelines in wgpu-core and wgpu**: gfx-rs/wgpu#10144, merged
  in while it is in review. Ray tracing pipelines and passes, shader
  binding tables, and an intersection index on `TlasInstance`.
- **What ray tracing pipelines lacked**, on top of #10144:
  - naga: `ignoreIntersection()` and `terminateRay()` in any-hit stages
    (`RayPipelineFunction::IgnoreIntersection`, `TerminateRay`), and
    `traceRay(structure, descriptor, &payload, hit_group_offset,
    miss_index)` (`RayGroups`, gfx-rs/wgpu#8894). Out-of-range choices are
    safe where the SPIR-V writer is told the pipeline's counts
    (`Options::ray_tracing_pipeline_groups`, which wgpu-hal sets): both
    are clamped, and the shader binding table holds as many empty hit
    groups past the last as an offset can reach.
  - wgpu: several miss stages (`RayTracingPipelineDescriptor::misses`),
    `RayTracingPass::trace_rays_indirect`, and timestamp writes on a ray
    tracing pass. An indirect trace's size is not checked against the
    device's limits, as an indirect dispatch's is.
  - Procedural geometry: `@intersection` stages, `reportIntersection`,
    `var<ray_hit_attribute>`, and `RayTracingIntersectionDescriptor::Procedural`
    hit groups for AABB `Blas`es; `rayQueryCandidateAabbOpaque` in ray
    queries. Each hit group's attributes are checked against its stages'.
  - Callables: `@callable` stages, `executeCallable`, `callable_data` and
    `incoming_callable_data`, and the shader binding table's callable
    region (`RayTracingPipelineDescriptor::callables`).
  - Per-instance hit groups and flags: `TlasInstance::flags`
    (`TlasInstanceFlags`: culling, facing, opacity), traces stepping hit
    groups by geometry (`traceRay(.., offset, stride, miss)`,
    `RayTracingPipelineDescriptor::max_geometry_stride`), and every hit
    group an instance can reach checked, at each trace, to be of its
    geometry's kind. `incoming_ray_flags` in the stages.
  - Position fetch in ray tracing pipelines: `hit_triangle_vertex_positions`,
    through structures built with `ALLOW_RAY_HIT_VERTEX_RETURN`.
  - DirectX 12: naga's HLSL writer writes ray tracing stages as DXIL library
    exports, and wgpu-hal makes them state objects, traced with
    `DispatchRays` and, indirectly, `ExecuteIndirect`. DXC compiles them
    with `-disable-payload-qualifiers`.
  - Motion blur (`Features::EXPERIMENTAL_RAY_TRACING_MOTION_BLUR`, Vulkan's
    `VK_NV_ray_tracing_motion_blur`): `AccelerationStructureFlags::ALLOW_MOTION`,
    `BlasTriangleGeometry::end_vertex_buffer`, `TlasInstance::end_transform`
    (matrix motion), `traceRayMotion` and `current_ray_time`. A top level
    that moves needs `VkAccelerationStructureMotionInfoNV` on creation: the
    device is lost without it.
  - Hit objects (`Features::EXPERIMENTAL_RAY_TRACING_INVOCATION_REORDER`,
    Vulkan's `VK_NV_ray_tracing_invocation_reorder`): `hit_object`,
    `hitObjectTraceRay`, records, queries, `hitObjectExecute` and
    `reorderThread`. On NVIDIA's 621.01 the hit object's transforms read as
    zeros; its other values are right.
  - Opacity micromaps (`Features::EXPERIMENTAL_RAY_TRACING_OPACITY_MICROMAP`,
    `VK_EXT_opacity_micromap`): `BlasTriangleGeometrySizeDescriptor::opacity_micromap`,
    `BlasTriangleGeometry::opacity_micromap`, the instance flags, and
    `RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE`. wgpu-hal's `Blas` keeps a
    micromap for each geometry with one, made with it and built before it in
    its own scratch; such a `Blas` is not compacted.
  - Spheres and linear swept spheres
    (`Features::EXPERIMENTAL_RAY_TRACING_LINEAR_SWEPT_SPHERES`,
    `VK_NV_ray_tracing_linear_swept_spheres` with `VK_KHR_maintenance5`):
    `BlasGeometrySizeDescriptors::Spheres`, `BlasGeometries::SphereGeometries`,
    the `hit_is_sphere`, `hit_is_lss`, `hit_sphere_*`, `hit_lss_*` built-ins
    and the hit objects' sphere queries. ash has no bindings for the
    extension: wgpu-hal's are in `vulkan/lss.rs`. Pipelines take its flag
    through `VkPipelineCreateFlags2CreateInfo`. NVIDIA's hit kinds for them
    are 0xCE and 0xCC.
  - naga's HLSL snapshots take ray tracing stages (`library` in the `.ron`,
    checked as `lib_6_x` without an entry point).
- **Incoming ray payloads through compaction**: naga's compaction, which
  wgpu-core runs on every pipeline stage, neither kept a ray tracing
  stage's incoming payload nor remapped its handle, so a miss stage that
  never touches its payload failed pipeline creation with a panic.
- **Binding arrays of uniform buffers in SPIR-V**: naga decorated the
  structs of storage buffer binding arrays as `Block`s, but not those of
  uniform buffers, which Vulkan requires of both.
- **No timeline semaphores on PowerVR** (`wgpu-hal/src/vulkan/adapter.rs`,
  beside trunk's VeriSilicon exclusion): MediaTek's PowerVR drivers
  dereference null inside `vkQueueSubmit` with them. Revving crashed on its
  first frames on a moto g54 5G (`vulkan.mtk.so`) and a moto g play 2023
  (`vulkan.mt6765.so`) in Firebase Test Lab, and runs on both with fences.
- **Multisampled render-to-texture only without a depth attachment**
  (`wgpu-hal/src/gles/command.rs`): a pass that lets go of its
  multisampled colour and resolves it into a texture drew straight into
  that texture (`EXT_multisampled_render_to_texture`) beside its
  multisampled depth renderbuffer, a framebuffer Mali's OpenGL ES driver
  (a POCO X7's Mali-G615) calls incomplete, so that nothing was drawn:
  branding-motion's intro, in Revving, came out black. With a depth
  attachment the colour is resolved by a blit, as where it is stored.
- **Multisampled textures as `TEXTURE_2D_MULTISAMPLE`** (`wgpu-hal/src/gles`):
  a multisampled texture that is also read (`TEXTURE_BINDING`, so not a
  renderbuffer) was made a `TEXTURE_2D`, which `glTexStorage2DMultisample`
  cannot give samples to: it had no storage, and every framebuffer it was
  in was invalid. It is now made, attached and bound with the multisampled
  target, without the sampler state GLES refuses on it. Revving's High,
  whose multisampled depth the smoke reads, drew nothing of the engine.
- **A lost device is reported, not panicked over**: a phone's driver out of
  memory loses the device for good, and the next call stopped the app before
  its lost callback could be acted on. `Device::poll` returns
  `PollError::DeviceLost`; `Surface::get_current_texture`, never configured
  for want of a device, `SurfaceStatus::Lost`; `create_buffer_init` the
  invalid buffer, as `create_buffer` does; and `Queue` is dropped out of
  memory as it is lost.
- **A minute for OpenGL ES's context** (`wgpu-hal/src/gles/egl.rs`), not 6
  seconds: a program is compiled holding it, over 4 s for one shader on a
  PowerVR GE8320, and a thread that waited longer panicked.
- **No debug groups on Android's Adreno in OpenGL ES**
  (`wgpu-hal/src/gles/adapter.rs`): drivers of Android 9 read a group's name
  past its length and segfault. `GlDebugFns::ForceEnabled` still has them.

## What trunk changed for its users

Moving the workspaces from 30.0.1 to trunk took: `..Default::default()` in
`DeviceDescriptor` and `TextureViewDescriptor` literals (`default_queue`,
`swizzle`), `Queue::submit` returning `Option<SubmissionIndex>` (`None` on
WebGPU), `TextureFormat::is_srgb` renamed `has_srgb_suffix`, wgpu-hal's
`create_buffer` returning the allocated size too, `TlasInstance::new` taking
an intersection index, and naga's `RayQueryFunction::Begin`. Its WebGPU
bindings need js-sys/web-sys 0.3.104 or later.

naga's snapshot tests (`cargo test -p naga --test naga snapshots`) need
`spirv-cross` and `spirv-as` from the Vulkan SDK on the path. The GPU tests
need a `.gpuconfig`: `WGPU_INFO_SAVE_GPUCONFIG_REPORT=1 cargo test -p wgpu-info
-- generate_gpuconfig_report` writes one, and without nextest they run one at
a time (`cargo test -p wgpu-test --test wgpu-gpu -- <filter> --test-threads=1`).
