//! Making an image for a texture (`make_image`: a placed or object texture, its memory, its first fill) and the
//! indexes `destroy_object` uses to let one go. Moved out of lib.rs unchanged (AGENTS.md rule 4, image-create).

use crate::*;

/// The early returns of `make_linear_in_place`, in counter order. A device limit and a choice of ours
/// both show up here; the names say what happened, not who is to blame (TASKS "count the reasons").
pub(crate) const LINEAR_SKIP_REASONS: [&str; 18] = [
    "not 2D", "render target", "MSAA", "array", "mips", "format unmapped", "depth or BC format",
    "no texture info", "source not title memory", "info tiling/mips/layers", "title bytes short",
    "no umem memory", "format features", "external query", "layout or memory", "create image failed",
    "bind failed", "barrier failed",
];

/// Linear textures bound in place (`made`) and why the other attempts took a copying image instead: one counter
/// per early return of `make_linear_in_place`, counted per attempt (the same texture can be attempted more than
/// once), shown with the tiling counts (rule 32).
#[derive(Default)]
pub(crate) struct InPlace {
    pub(crate) made: u64,
    pub(crate) skips: [u64; LINEAR_SKIP_REASONS.len()],
}

impl VulkanBackend {
    pub(crate) fn make_image(&mut self, desc: &ResourceDesc, id: u64, key: Option<frame::texture::TexKey>) -> Result<Img, String> {
        // Past the VRAM line, a texture filled from title memory goes to GTT (`texture_place`, srclife.rs); taken here
        // so no other image takes it.
        let gtt_wanted = std::mem::take(&mut self.life.next_in_gtt);
        if let Some(k) = key.filter(|_| self.live) {
            let t0 = crate::tick::Tick::now();
            let made = self.make_linear_in_place(desc, k)?;
            self.pf("img:  linear in place (try)", t0);
            if let Some(img) = made {
                self.tex_in_place.made += 1; self.arena.made(img.image, self.serial);
                return Ok(img);
            }
        }
        let depth_cap = desc.flags & 2 != 0;
        let (fmt, bpp) = fmt::dxgi(desc.format, depth_cap).ok_or_else(|| format!("DXGI format {} unmapped", desc.format))?;
        let is_depth = fmt::is_depth(fmt);
        let (ty, extent, layers) = match desc.dimension {
            2 => (vk::ImageType::TYPE_1D, vk::Extent3D { width: desc.width as u32, height: 1, depth: 1 }, u32::from(desc.depth_or_array)),
            3 => (vk::ImageType::TYPE_2D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: 1 }, u32::from(desc.depth_or_array)),
            4 => (vk::ImageType::TYPE_3D, vk::Extent3D { width: desc.width as u32, height: desc.height, depth: u32::from(desc.depth_or_array) }, 1),
            _ => return Err("not a texture".into()),
        };
        let mut mips = desc.mip_levels();
        if desc.mips == 0 {
            // Counted: MipLevels 0 used to make one level here while the fill counted the chain.
            self.note("texture with MipLevels 0 (full chain)", || format!("{}x{} fmt {} -> {mips} levels", desc.width, desc.height, desc.format));
        }
        let (mut extent, mut base) = (extent, 0);
        // A placed texture read from a level other than 0: only the levels from there on.
        if let (true, Some(k @ frame::texture::TexKey::Placed { .. }), Some(&first)) = (self.live && desc.flags & 7 == 0, key, self.held_from.get(&id)) {
            base = self.tex.as_mut().and_then(|p| p(&k)).map_or(0, |(info, _)| info.base_level(first)).min(mips - 1);
            if base > 0 {
                extent = vk::Extent3D { width: (extent.width >> base).max(1), height: (extent.height >> base).max(1), depth: 1 };
                mips -= base;
                self.base_images += 1;
            }
        }
        let tp = crate::tick::Tick::now();
        let props = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, fmt) }.optimal_tiling_features;
        self.pf("img:   of which format properties (vkGetPhysicalDeviceFormatProperties)", tp);
        let mut usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let extended = self.storage_needs_extended_usage(desc, fmt, props);
        if props.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) || extended {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        self.census_target(desc, fmt, is_depth || props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT));
        if is_depth {
            usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else if props.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
            usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        let mut flags = vk::ImageCreateFlags::MUTABLE_FORMAT;
        if extended {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE;
        }
        if ty == vk::ImageType::TYPE_2D && layers % 6 == 0 && extent.width == extent.height {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if ty == vk::ImageType::TYPE_3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(ty)
            .format(fmt)
            .extent(extent)
            .mip_levels(mips)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::from_raw(desc.samples.max(1)))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        unsafe {
            let t0 = crate::tick::Tick::now();
            let image = self.d.dev.create_image(&ci, None).map_err(|e| format!("create_image {desc:?}: {e}"))?;
            self.pf("img:   of which vkCreateImage", t0);
            let tq = crate::tick::Tick::now();
            let req = self.d.dev.get_image_memory_requirements(image);
            self.pf("img:   of which vkGetImageMemoryRequirements", tq);
            let tq = crate::tick::Tick::now();
            // Live: from a block (one allocation per 256 MiB, not per image); its memory is null in
            // the Img and goes back to the arena with the image.
            let gtt = gtt_wanted.then(|| self.gtt_memory_type(req.memory_type_bits)).flatten();
            let ty = gtt.or_else(|| self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL));
            let sub = if self.live { ty.and_then(|ty| self.arena_memory(image, ty, req)) } else { None };
            let mem = match sub {
                Some((m, off, piece)) => {
                    let tb = crate::tick::Tick::now();
                    self.d.dev.bind_image_memory(image, m, off).map_err(|e| e.to_string())?;
                    self.pf("img:    of which vkBindImageMemory", tb);
                    self.arena_of.insert(image, piece);
                    if gtt.is_some() {
                        self.life.in_gtt(image, req.size);
                    }
                    vk::DeviceMemory::null()
                }
                None => {
                    let mem = self.own_memory(req, image)?;
                    self.d.dev.bind_image_memory(image, mem, 0).map_err(|e| e.to_string())?;
                    mem
                }
            };
            self.pf("img:   of which arena/own memory + vkBindImageMemory", tq);
            self.pf("img:  vkCreateImage + memory (arena or own)", t0);
            let aspect = aspect_of(fmt, false);
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect_of(fmt, true)).level_count(vk::REMAINING_MIP_LEVELS).layer_count(vk::REMAINING_ARRAY_LAYERS);
            let clear_color = vk::ClearColorValue::default();
            let clear_depth = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
            // Live: the clear only for images no fill covers (a filled texture is all overwritten).
            let live = self.live;
            self.record_setup(|d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .dst_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .subresource_range(range);
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
                if !live && !crate::fmt::is_bc(fmt) {
                    if is_depth {
                        d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                    } else {
                        d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                    }
                }
            })?;
            if !live && crate::fmt::is_bc(fmt) { self.clear_compressed(image, desc, mips, layers)?; }
            let _ = aspect;
            let img = Img { image, mem, desc: *desc, fmt, bpp, layers, mips, depth: is_depth, base };
            let t0 = crate::tick::Tick::now();
            self.upload(id, &img, key)?;
            self.pf("img:  upload (provider, fill prepare, record)", t0);
            if live && !self.tex_filled(id) {
                if crate::fmt::is_bc(fmt) {
                    self.clear_compressed(image, desc, mips, layers)?;
                } else {
                    self.record_setup(|d, cb| {
                        if is_depth {
                            d.dev.cmd_clear_depth_stencil_image(cb, image, vk::ImageLayout::GENERAL, &clear_depth, &[range]);
                        } else {
                            d.dev.cmd_clear_color_image(cb, image, vk::ImageLayout::GENERAL, &clear_color, &[range]);
                        }
                    })?;
                }
            }
            Ok(img)
        }
    }

    /// Live: a linear console texture as a linear-tiling image bound over its own title memory
    /// (umem): no fill, no refresh, the title's writes are the image's, and shaders' writes through
    /// unordered views are the title's (one memory, as on the console: the ocean's linear maps the
    /// CPU reads for buoyancy, texback.rs). Only where the layouts agree: 2D, one mip and layer, not
    /// block compressed, not a render target or depth, the driver's row pitch equal to the console's
    /// (256-byte rows), the memory type and alignment fitting. `None`: made the usual way (filled).
    pub(crate) fn make_linear_in_place(&mut self, desc: &ResourceDesc, k: frame::texture::TexKey) -> Result<Option<Img>, String> {
        const TARGET: u32 = 1 | 2;
        const UNORDERED: u32 = 4;
        if desc.dimension != 3 { self.tex_in_place.skips[0] += 1; return Ok(None); }
        if desc.flags & TARGET != 0 { self.tex_in_place.skips[1] += 1; return Ok(None); }
        if desc.samples > 1 { self.tex_in_place.skips[2] += 1; return Ok(None); }
        if desc.depth_or_array > 1 { self.tex_in_place.skips[3] += 1; return Ok(None); }
        if desc.mip_levels() > 1 { self.tex_in_place.skips[4] += 1; return Ok(None); }
        let uav = desc.flags & UNORDERED != 0;
        let Some((fmt, bpp)) = fmt::dxgi(desc.format, false) else { self.tex_in_place.skips[5] += 1; return Ok(None) };
        if fmt::is_depth(fmt) || fmt::is_bc(fmt) {
            self.tex_in_place.skips[6] += 1;
            return Ok(None);
        }
        let Some(info) = self.tex.as_mut().and_then(|p| p(&k)).map(|(i, _)| i) else { self.tex_in_place.skips[7] += 1; return Ok(None) };
        let frame::texture::Source::TitleMemory { address, tiled_bytes } = info.source else { self.tex_in_place.skips[8] += 1; return Ok(None) };
        if info.tiling != frame::texture::Tiling::Linear || info.mips != 1 || info.layers != 1 {
            self.tex_in_place.skips[9] += 1;
            return Ok(None);
        }
        let (w, h) = (desc.width as u32, desc.height.max(1));
        let pitch = (u64::from(w) * u64::from(bpp)).next_multiple_of(256);
        if tiled_bytes < pitch * u64::from(h) {
            self.tex_in_place.skips[10] += 1;
            return Ok(None);
        }
        let Some(((mem, off, remaining, ty), handle)) = self.tm.as_ref().and_then(|t| Some((t.m.memory_of(address as usize)?, t.m.chunk_handle()))) else { self.tex_in_place.skips[11] += 1; return Ok(None) };
        let feats = unsafe { self.d.instance.get_physical_device_format_properties(self.d.phys, fmt) }.linear_tiling_features;
        if !feats.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) || (uav && !feats.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)) {
            self.tex_in_place.skips[12] += 1;
            return Ok(None);
        }
        // Unordered views store to it; ClearUnorderedAccessView clears it as a transfer. A host.bin
        // footprint copies into it too, so the destination usage is not conditional on `uav`.
        let usage = if uav { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::empty() };
        let img_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | usage;
        // The title's memory is external (umem `chunk_handle`: an opaque fd on RADV), so the image declares that
        // handle type (VUID-vkBindImageMemory-memory-02728) and the driver must support it for this
        // image (VUID-VkExportMemoryAllocateInfo-handleTypes-09860). RADV supports it for every linear
        // 2D colour format checked; where a driver does not, the usual (copying) image is made.
        let mut ext_info = vk::PhysicalDeviceExternalImageFormatInfo::default().handle_type(handle);
        let fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(fmt)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(img_usage)
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .push_next(&mut ext_info);
        let mut ext_props = vk::ExternalImageFormatProperties::default();
        let mut props = vk::ImageFormatProperties2::default().push_next(&mut ext_props);
        let ext_ok = unsafe { self.d.instance.get_physical_device_image_format_properties2(self.d.phys, &fmt_info, &mut props) }.is_ok()
            && ext_props.external_memory_properties.compatible_handle_types.contains(handle);
        if !ext_ok {
            self.tex_in_place.skips[13] += 1;
            self.note("linear texture not in place: the driver offers no image of the exported handle type", || format!("{w}x{h} fmt {fmt:?}"));
            return Ok(None);
        }
        let mut ext_mem = vk::ExternalMemoryImageCreateInfo::default().handle_types(handle);
        let ci = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .image_type(vk::ImageType::TYPE_2D)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(img_usage)
            // An image with external handle types starts UNDEFINED (VUID-VkImageCreateInfo-pNext-01443).
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_mem);
        unsafe {
            let Ok(image) = self.d.dev.create_image(&ci, None) else { self.tex_in_place.skips[15] += 1; return Ok(None) };
            let layout = self.d.dev.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: 0 });
            let req = self.d.dev.get_image_memory_requirements(image);
            let fits = layout.offset == 0 && layout.row_pitch == pitch && req.memory_type_bits & (1 << ty) != 0 && off % req.alignment.max(1) == 0 && req.size <= remaining;
            if !fits {
                self.tex_in_place.skips[14] += 1;
                self.note("linear texture not in place (layout or memory does not fit)", || format!("{w}x{h} fmt {} pitch {pitch} driver {} off {off:#x} align {:#x} size {}/{remaining}", desc.format, layout.row_pitch, req.alignment, req.size));
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            if self.d.dev.bind_image_memory(image, mem, off).is_err() {
                self.tex_in_place.skips[16] += 1;
                self.d.dev.destroy_image(image, None);
                return Ok(None);
            }
            // The contents are the title's, written outside this image: acquired from the external
            // queue family in GENERAL, the layout linear data is in (a transition from UNDEFINED would
            // leave them undefined). No metadata on a linear image, so the driver does no work.
            let family = self.d.family;
            let barrier = self.record_setup(|d, cb| {
                let b = vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(family)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                    .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
                d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            });
            if let Err(e) = barrier {
                self.tex_in_place.skips[17] += 1;
                return Err(e);
            }
            self.count_tiling(&info);
            // The memory is umem's: never freed with the image (a null memory frees nothing).
            Ok(Some(Img { image, mem: vk::DeviceMemory::null(), desc: *desc, fmt, bpp, layers: 1, mips: 1, depth: false, base: 0 }))
        }
    }

    /// The non-zero early-return counts, for the stats line next to `tiling: linear` (rule 32).
    pub(crate) fn linear_skip_report(&self) -> String {
        LINEAR_SKIP_REASONS.iter().zip(self.tex_in_place.skips).filter(|(_, n)| *n != 0)
            .map(|(name, n)| format!("{name} {n}")).collect::<Vec<_>>().join(", ")
    }
}
