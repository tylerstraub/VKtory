//! The mapping operations (commit, views, pools, protection), with their system calls outside
//! the state lock.
//!
//! Each operation runs in three steps:
//! 1. Under the state lock: wait until no other operation has claimed its title range (or, for
//!    the ones that free memory, the chunks it frees and the ranges they are mapped at), do the
//!    bookkeeping that must come before the system call (allocate, carve what goes away and queue
//!    its unbinds), and claim the range and the chunks whose fds the call uses.
//! 2. Without the lock: mmap / map_none / mprotect.
//! 3. Under the lock again: publish what was mapped (lookup, binds) and drop the claim.
//!
//! *Why:* the title's mapping threads held the state lock through those calls; title threads
//! waited 14-16 s per 5 s summed for it in the streaming dip, and the renderer's short lock users
//! (`bind_wait`, and then the bounded-stores guard) waited behind them (streaming.md, hand-off 2). The kernel orders
//! mmap/munmap of one process on its mmap lock anyway; what this buys is that bookkeeping and
//! the renderer's short lock users no longer wait for a system call.
//!
//! What a claim keeps: two operations on overlapping title ranges run one after the other, in
//! the order they claimed (as under one lock), so the bookkeeping and the kernel's mappings agree;
//! a chunk is never freed (fd closed, `bury`) while a call maps its fd. Unchanged: the order of
//! bookkeeping and system call per operation (a view is entered in the lookup after its mmap
//! returned; an unview leaves the lookup and queues its unbind before its munmap), and the sparse
//! binds (queued at the same points, under the lock, `binds.rs`).
//!
//! Reference: no victory-gpu counterpart (the D3D12 path maps title memory through Wine's
//! sections, and Wine holds its `virtual_mutex` through mmap; that is the behaviour this
//! replaces). The D3D12 path's answer to the same contention was fewer calls (xmem.rs
//! `Section::window`, one kept view instead of one per DirectStorage write).

use crate::lockwait;
use crate::lookup::PAGE;
use crate::{map_fd, map_none, os_err, Block, BlockState, Error, Extent, Kind, Memory, Pool, PoolState, Prot, Result, State};
use crate::{WIN_SHIFT, WIN_SIZE};
use std::collections::BTreeSet;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::MutexGuard;

type Guard<'a> = MutexGuard<'a, State>;

/// What one operation claimed (`State::busy`, `State::busy_chunks`) until its system calls are done.
#[derive(Default)]
pub(crate) struct Claim {
    ranges: Vec<(usize, usize)>,
    chunks: Vec<u32>,
}

impl State {
    fn range_free(&self, s: usize, e: usize) -> bool {
        !self.busy.range(..e).next_back().is_some_and(|(_, &be)| be > s)
    }

    /// No claim on any of `chunks`, nor on a title range they are mapped at (looked up from the
    /// claims, a handful, not from every mapping).
    fn chunks_free(&self, chunks: &[u32]) -> bool {
        chunks.iter().all(|c| !self.busy_chunks.contains_key(c))
            && self.busy.iter().all(|(&s, &e)| {
                !self.maps.range(..e).rev().take_while(|(&ms, m)| ms + m.len as usize > s).any(|(_, m)| chunks.contains(&m.chunk))
            })
    }

    fn claim(&mut self, ranges: Vec<(usize, usize)>, chunks: Vec<u32>) -> Claim {
        for &(s, e) in &ranges {
            self.busy.insert(s, e);
        }
        for &c in &chunks {
            *self.busy_chunks.entry(c).or_insert(0) += 1;
        }
        Claim { ranges, chunks }
    }
}

impl Memory {
    #[track_caller]
    pub(crate) fn lock_state(&self) -> Guard<'_> {
        lockwait::lock(&self.state).unwrap()
    }

    /// Waits (the lock released meanwhile) until `clear` holds; the wait is timed as a lock wait.
    #[track_caller]
    fn wait_for<'a>(&'a self, mut st: Guard<'a>, clear: impl Fn(&State) -> bool) -> Guard<'a> {
        while !clear(&st) {
            let t0 = std::time::Instant::now();
            st = self.idle.wait(st).unwrap();
            lockwait::add(t0.elapsed());
        }
        st
    }

    fn unclaim(&self, st: &mut State, c: Claim) {
        for (s, _) in c.ranges {
            st.busy.remove(&s);
        }
        for ch in c.chunks {
            if let Some(n) = st.busy_chunks.get_mut(&ch) {
                *n -= 1;
                if *n == 0 {
                    st.busy_chunks.remove(&ch);
                }
            }
        }
        self.idle.notify_all();
    }

    /// Step 3 of the unmapping operations: replace the removed pieces mapped for the CPU by reservations
    /// (a GPU-only piece has nothing mapped), then drop the claim.
    fn finish_unmap(&self, removed: &[(usize, u64, bool)], c: Claim) {
        for &(a, l, cpu) in removed {
            if cpu {
                unsafe { map_none(a, l) };
            }
        }
        let mut st = self.lock_state();
        self.unclaim(&mut st, c);
    }

    /// Allocate `len` bytes of `kind` and map them at exactly `addr`.
    ///
    /// The range must be address space the caller owns (e.g. from [`crate::reserve`]
    /// or committed through Wine first); whatever is there is replaced. It
    /// must not overlap memory this library already maps. If `kind` is
    /// `Vram` and VRAM is full, the block is placed in `GttWriteCombined`
    /// (see `Block::kind`) and the spill is logged.
    pub fn commit(&self, kind: Kind, addr: usize, len: u64) -> Result<Block> {
        self.commit_prot(kind, addr, len, Prot::ReadWrite)
    }

    /// `commit` with an initial CPU protection (the title often commits as
    /// no-access and opens it later with `protect`). The kind never depends on it.
    pub fn commit_prot(&self, kind: Kind, addr: usize, len: u64, prot: Prot) -> Result<Block> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let requested = kind;
        let kind = self.placed(self.cfg.force_kind.unwrap_or(kind));
        Self::check_range(addr, len)?;
        let end = addr + len as usize;
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(addr, end));
        let held = crate::span!("held commit_prot");
        if st.maps.range(..end).next_back().map(|(&s, m)| s + m.len as usize > addr).unwrap_or(false) {
            return Err(Error::Overlap);
        }
        let (kind_got, extents) = unsafe {
            match self.alloc_extents(&mut st, kind, len) {
                Ok(e) => (kind, e),
                Err(Error::OutOfMemory(_)) if kind == Kind::Vram && self.has_kind(Kind::GttWriteCombined) => {
                    st.stats.spills += 1;
                    self.log(&format!("VRAM full ({} MiB held), spilling {} KiB commit at {addr:#x} to GTT write-combined",
                        self.held[0].load(Relaxed) >> 20, len >> 10));
                    (Kind::GttWriteCombined, self.alloc_extents(&mut st, Kind::GttWriteCombined, len)?)
                }
                Err(e) => return Err(e),
            }
        };
        let id = st.next_block;
        st.next_block += 1;
        let fds: Vec<i32> = extents.iter().map(|x| st.chunks[&x.chunk].fd).collect();
        let claim = st.claim(vec![(addr, end)], extents.iter().map(|x| x.chunk).collect());
        drop(held);
        drop(st);

        let mut mapped = 0;
        let mut res = Ok(());
        for (x, &fd) in extents.iter().zip(&fds) {
            if let Err(e) = unsafe { map_fd(fd, x.chunk_off, x.len, addr + x.block_off as usize, prot.bits()) } {
                res = Err(e);
                break;
            }
            mapped += 1;
        }
        if res.is_err() {
            for x in extents.iter().take(mapped) {
                unsafe { map_none(addr + x.block_off as usize, x.len) };
            }
        }

        let mut st = self.lock_state();
        let _held = crate::span!("held commit_prot");
        self.unclaim(&mut st, claim);
        if let Err(e) = res {
            for x in extents {
                self.used[kind_got.index()].fetch_sub(x.len, Relaxed);
                unsafe { self.free_piece(&mut st, x.chunk, x.chunk_off, x.len) };
            }
            return Err(e);
        }
        st.blocks.insert(id, BlockState { kind: kind_got, extents: Vec::new(), mappings: BTreeSet::new() });
        let mut out = Vec::new();
        for x in &extents {
            self.insert_mapping(&mut st, addr + x.block_off as usize, x.len, id, x.chunk, x.chunk_off, true, true)?;
            let c = &st.chunks[&x.chunk];
            let (memory, memory_offset) = (c.memory, x.chunk_off);
            let t = (addr + x.block_off as usize) as u64;
            let w = st.windows[&(t >> WIN_SHIFT)];
            let (buffer, buffer_offset, device_address) = (w.buffer, t & (WIN_SIZE - 1), w.da + (t & (WIN_SIZE - 1)));
            out.push(Extent { block_offset: x.block_off, len: x.len, memory, memory_offset, buffer, buffer_offset, device_address });
        }
        st.blocks.get_mut(&id).unwrap().extents = extents;
        Ok(Block { id, kind: kind_got, requested, addr, len, extents: out })
    }

    /// Step 2 and 3 of the mapping operations: mmap each piece `(dst, len, chunk, chunk_off, fd)`
    /// read-write (`cpu`; a GPU-only view maps nothing), then enter the ones mapped (in order, up to the
    /// first failure) and drop the claim.
    fn map_pieces(&self, block: u64, pieces: &[(usize, u64, u32, u64, i32)], claim: Claim, pool: bool, cpu: bool) -> Result<()> {
        let mut res = Ok(());
        let mut mapped = if cpu { 0 } else { pieces.len() };
        for &(dst, len, _, chunk_off, fd) in pieces.iter().take_while(|_| cpu) {
            if let Err(e) = unsafe { map_fd(fd, chunk_off, len, dst, libc::PROT_READ | libc::PROT_WRITE) } {
                res = Err(e);
                break;
            }
            mapped += 1;
        }
        let mut st = self.lock_state();
        let _held = if pool { crate::span!("held pool_view") } else { crate::span!("held view") };
        self.unclaim(&mut st, claim);
        for &(dst, len, chunk, chunk_off, _) in &pieces[..mapped] {
            // A CPU view replaced by a GPU-only one leaves its old CPU mapping behind; the callers unview
            // first (victory-hle xmem `hide`), so that is our own bookkeeping gone wrong (rule 32).
            let old = self.carve(&mut st, dst, dst + len as usize, false)?;
            if !cpu && old.iter().any(|r| r.2) {
                crate::loud::fail("umem: GPU-only view over a CPU-mapped range (its CPU mapping stays)", || format!("{dst:#x}+{len:#x}"));
            }
            self.insert_mapping(&mut st, dst, len, block, chunk, chunk_off, true, cpu)?;
        }
        res
    }

    /// Show `[offset, offset+len)` of `block` at `at`, replacing whatever
    /// this library mapped there. 4 KiB granularity. The GPU sees the same
    /// bytes at the same buffer offsets (see `gpu_address_of`).
    pub fn view(&self, block: &Block, offset: u64, len: u64, at: usize) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        if !offset.is_multiple_of(PAGE) || offset.checked_add(len).is_none_or(|e| e > block.len) {
            return Err(Error::Invalid("view outside block / unaligned offset"));
        }
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(at, at + len as usize));
        let held = crate::span!("held view");
        let Some(bs) = st.blocks.get(&block.id) else { return Err(Error::UnknownBlock) };
        let mut pieces = vec![];
        for x in &bs.extents {
            let lo = offset.max(x.block_off);
            let hi = (offset + len).min(x.block_off + x.len);
            if lo >= hi {
                continue;
            }
            pieces.push((at + (lo - offset) as usize, hi - lo, x.chunk, x.chunk_off + (lo - x.block_off), st.chunks[&x.chunk].fd));
        }
        let claim = st.claim(vec![(at, at + len as usize)], pieces.iter().map(|p| p.2).collect());
        drop(held);
        drop(st);
        self.map_pieces(block.id, &pieces, claim, false, true)
    }

    /// Drop our mappings in `[at, at+len)`; the range stays reserved (PROT_NONE).
    pub fn unview(&self, at: usize, len: u64) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        let end = at + len as usize;
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(at, end));
        let held = crate::span!("held unview");
        st.lazy_now = crate::binds::lazy_unbind_on();
        let removed = self.carve(&mut st, at, end, true);
        st.lazy_now = false;
        let removed = removed?;
        let claim = st.claim(vec![(at, end)], vec![]);
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Carves every mapping of `chunks` (queueing their unbinds) and claims the removed ranges; the
    /// caller frees the chunks next, still under the lock, and calls `finish_unmap` after it.
    fn carve_chunks(&self, st: &mut State, chunks: &[u32]) -> Result<(Vec<(usize, u64, bool)>, Claim)> {
        let hits: Vec<(usize, u64)> = st.maps.iter().filter(|(_, m)| chunks.contains(&m.chunk)).map(|(&s, m)| (s, m.len)).collect();
        let mut removed = vec![];
        for (s, l) in hits {
            removed.extend(self.carve(st, s, s + l as usize, true)?);
        }
        let claim = st.claim(removed.iter().map(|&(a, l, _)| (a, a + l as usize)).collect(), vec![]);
        Ok((removed, claim))
    }

    /// Unmap the block and all its views (ranges stay reserved), free its
    /// memory. The caller guarantees the GPU is done with it.
    pub fn decommit(&self, block: &Block) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let st = self.lock_state();
        let chunks_of = |st: &State| st.blocks.get(&block.id).map(|b| b.extents.iter().map(|x| x.chunk).collect::<Vec<_>>());
        let mut st = self.wait_for(st, |st| chunks_of(st).is_none_or(|c| st.chunks_free(&c)));
        let held = crate::span!("held decommit");
        let bs = st.blocks.get(&block.id).ok_or(Error::UnknownBlock)?;
        let starts: Vec<usize> = bs.mappings.iter().copied().collect();
        let mut removed = vec![];
        for s in starts {
            if let Some(len) = st.maps.get(&s).map(|m| m.len) {
                removed.extend(self.carve(&mut st, s, s + len as usize, true)?);
            }
        }
        let claim = st.claim(removed.iter().map(|&(a, l, _)| (a, a + l as usize)).collect(), vec![]);
        let bs = st.blocks.remove(&block.id).unwrap();
        for x in bs.extents {
            self.used[bs.kind.index()].fetch_sub(x.len, Relaxed);
            unsafe { self.free_piece(&mut st, x.chunk, x.chunk_off, x.len) };
        }
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Change the CPU protection of `[addr, addr+len)` without moving memory.
    /// Only the parts this library maps are touched; GPU access is unaffected.
    pub fn protect(&self, addr: usize, len: u64, prot: Prot) -> Result<()> {
        Self::check_range(addr, len)?;
        let (s, e) = (addr, addr + len as usize);
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(s, e));
        let held = crate::span!("held protect");
        // (A GPU-only view has no CPU mapping to protect: an mprotect there would change the caller's reservation.)
        let parts: Vec<(usize, usize)> = st.maps.range(..e).rev().take_while(|(&ms, m)| ms + m.len as usize > s)
            .filter(|(_, m)| m.cpu).map(|(&ms, m)| (ms.max(s), (ms + m.len as usize).min(e))).collect();
        let claim = st.claim(vec![(s, e)], vec![]);
        drop(held);
        drop(st);
        let mut res = Ok(());
        for (a, b) in parts {
            let _t = crate::span!("sys mprotect");
            if unsafe { libc::mprotect(a as *mut _, b - a, prot.bits()) } != 0 {
                res = Err(os_err());
                break;
            }
        }
        let mut st = self.lock_state();
        self.unclaim(&mut st, claim);
        res
    }

    /// Reads `out.len()` bytes at title address `at` from the memory behind umem's mappings, whether the
    /// range is mapped for the CPU or not (a GPU-only view, [`Self::pool_view_gpu_only`], has no CPU
    /// mapping). Each piece through a temporary read-only mapping of its chunk, under the state lock: for
    /// the few reads where reading the address itself failed (vkback selfread.rs `peek_small`, GPU wait
    /// values the GPU writes into GPU-only pages). Err if any byte is not in one of umem's mappings.
    pub fn read_backing(&self, at: usize, out: &mut [u8]) -> Result<()> {
        let st = self.lock_state();
        let mut done = 0;
        while done < out.len() {
            let a = at + done;
            let Some((&ms, m)) = st.maps.range(..=a).next_back().filter(|(&ms, m)| a < ms + m.len as usize) else {
                return Err(Error::Invalid("read_backing: address not in a umem mapping"));
            };
            let n = (out.len() - done).min(ms + m.len as usize - a);
            let off = m.chunk_off + (a - ms) as u64;
            let (base, pre) = (off / PAGE * PAGE, (off % PAGE) as usize);
            let fd = st.chunks[&m.chunk].fd;
            let _t = crate::span!("sys read_backing");
            // SAFETY: a fresh read-only mapping of our own chunk, unmapped below.
            let p = unsafe { libc::mmap(std::ptr::null_mut(), n + pre, libc::PROT_READ, libc::MAP_SHARED, fd, base as libc::off_t) };
            if p == libc::MAP_FAILED {
                return Err(os_err());
            }
            // SAFETY: `n` bytes from `pre` on lie in the mapping just made.
            unsafe {
                std::ptr::copy_nonoverlapping((p as *const u8).add(pre), out.as_mut_ptr().add(done), n);
                libc::munmap(p, n + pre);
            }
            done += n;
        }
        Ok(())
    }

    /// A physical page pool of `size` bytes of `kind`, backed on demand in
    /// `chunk_size` buffer objects (e.g. 2-64 MiB) the first time a view
    /// shows them. Nothing is allocated here.
    pub fn create_pool(&self, kind: Kind, size: u64, chunk_size: u64) -> Result<Pool> {
        if size == 0 || chunk_size == 0 || !chunk_size.is_multiple_of(PAGE) || chunk_size > self.max_bo || !size.is_multiple_of(chunk_size) {
            return Err(Error::Invalid("pool size must be a multiple of a 4 KiB-aligned chunk size <= max_bo"));
        }
        let kind = self.placed(kind);
        let mut st = self.lock_state();
        let block = st.next_block;
        st.next_block += 1;
        st.blocks.insert(block, BlockState { kind, extents: Vec::new(), mappings: BTreeSet::new() });
        let id = block;
        st.pools.insert(id, PoolState { block, kind, size, chunk_size, backing: vec![None; (size / chunk_size) as usize] });
        Ok(Pool(id))
    }

    /// Show `[offset, offset+len)` of the pool at `at`. Chunks not yet backed
    /// are allocated now, in the pool's kind (spilling VRAM to GTT write-combined
    /// when full; the kind is recorded per chunk, see `pool_chunk_kind`).
    ///
    /// The allocation runs without the state lock: the missing chunks are made (`make_chunk`,
    /// ~0.7 ms each), then the lock is taken again and they are entered where the backing is
    /// still missing. A chunk another caller backed meanwhile is freed unused. *Why:* in the
    /// streaming phase `vk new_chunk` was 1,177 of the 1,438 ms per 5 s the lock was held in
    /// pool_view, and the title's mapping threads waited 934 ms at this lock (stream4 m1-old).
    pub fn pool_view(&self, pool: Pool, offset: u64, len: u64, at: usize) -> Result<()> {
        self.pool_view_as(pool, offset, len, at, None)
    }

    /// [`Self::pool_view_as`] for the GPU alone: the range is bound in the title window, nothing is
    /// mapped for the CPU (whatever reservation the caller has there stays). For views in the title's
    /// GPU-only view spaces (console protection 0x800: no CPU access on the console either, victory-hle
    /// viewspace.rs): each CPU view was an mmap now and a map_none at its unview, ~5-15k a second in the
    /// boat stream-in (boat30-3). Our own writers reach such pages through the pool window; a CPU read
    /// of one goes through [`Self::read_backing`].
    pub fn pool_view_gpu_only(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>) -> Result<()> {
        self.pool_view_with(pool, offset, len, at, want, false)
    }

    /// [`Self::pool_view`], with the kind for the chunks this view backs (`None`: the pool's kind). The caller
    /// knows how the title reaches the pages through this view (victory-hle viewspace.rs: a GPU-only or
    /// write-combined view space asks for VRAM, a cached CPU one for GTT cached); a chunk keeps the kind it
    /// was first backed in. VRAM spills to GTT write-combined when full, as for the pool's own kind.
    pub fn pool_view_as(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>) -> Result<()> {
        self.pool_view_with(pool, offset, len, at, want, true)
    }

    fn pool_view_with(&self, pool: Pool, offset: u64, len: u64, at: usize, want: Option<Kind>, cpu: bool) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(at, len)?;
        // Chunks made outside the lock for this view: (pool chunk index, objects, kind got).
        let mut made: Vec<(usize, crate::RawChunk, Kind)> = Vec::new();
        let result = loop {
            let st = self.lock_state();
            let mut st = self.wait_for(st, |st| st.range_free(at, at + len as usize));
            let held = crate::span!("held pool_view");
            let Some(p) = st.pools.get(&pool.0) else { break Err(Error::UnknownBlock) };
            let (size, cs, block, kind) = (p.size, p.chunk_size, p.block, self.placed(want.unwrap_or(p.kind)));
            if !offset.is_multiple_of(PAGE) || offset.checked_add(len).is_none_or(|e| e > size) {
                break Err(Error::Invalid("pool view outside pool / unaligned offset"));
            }
            let (first, last) = ((offset / cs) as usize, ((offset + len - 1) / cs) as usize);
            let missing: Vec<usize> = (first..=last)
                .filter(|&i| st.pools[&pool.0].backing[i].is_none() && !made.iter().any(|m| m.0 == i))
                .collect();
            if !missing.is_empty() {
                drop(held);
                drop(st);
                match unsafe { self.make_pool_chunks(&missing, kind, cs) } {
                    Ok(mut m) => { made.append(&mut m); continue; }
                    Err(e) => break Err(e),
                }
            }
            for (idx, raw, got) in std::mem::take(&mut made) {
                if st.pools[&pool.0].backing[idx].is_some() {
                    // Backed by another caller while this one allocated: never named, freed as is.
                    unsafe { self.free_raw_chunk(raw) };
                    continue;
                }
                let c = self.enter_chunk(&mut st, got, cs, true, raw);
                if got != kind {
                    st.stats.spills += 1;
                }
                st.chunks.get_mut(&c).unwrap().free.alloc(cs, PAGE).unwrap();
                self.used[got.index()].fetch_add(cs, Relaxed);
                st.pools.get_mut(&pool.0).unwrap().backing[idx] = Some((c, got));
            }
            let mut pieces = vec![];
            let mut lo = offset;
            while lo < offset + len {
                let idx = (lo / cs) as usize;
                let hi = (offset + len).min((idx as u64 + 1) * cs);
                let chunk = st.pools[&pool.0].backing[idx].expect("pool chunk backed above").0;
                pieces.push((at + (lo - offset) as usize, hi - lo, chunk, lo - idx as u64 * cs, st.chunks[&chunk].fd));
                lo = hi;
            }
            let claim = st.claim(vec![(at, at + len as usize)], pieces.iter().map(|p| p.2).collect());
            drop(held);
            drop(st);
            break self.map_pieces(block, &pieces, claim, true, cpu);
        };
        // Chunks left over from a failed attempt: never booked.
        for (_, raw, _) in made {
            unsafe { self.free_raw_chunk(raw) };
        }
        result
    }

    /// Makes the pool chunks `missing` (indices) of `size` bytes in `kind`, without the state lock:
    /// a VRAM pool spills to GTT write-combined when VRAM is full. On failure the ones made are freed.
    /// # Safety
    ///
    /// The caller must reserve the indices in `missing` and keep the state lock discipline of
    /// `Memory` (`can_grow` counts chunks entered by this call via `held`). Each returned raw chunk
    /// must later be entered or freed with `free_raw_chunk`.
    unsafe fn make_pool_chunks(&self, missing: &[usize], kind: Kind, size: u64) -> Result<Vec<(usize, crate::RawChunk, Kind)>> {
        let mut made = Vec::with_capacity(missing.len());
        for &idx in missing {
            // `can_grow` reads `held`, which counts a chunk once it is entered, so the chunks this call
            // made already count here. (Callers allocating at the same time can still pass
            // `vram_limit` by the chunks in flight, one view's worth each; the driver's heap budget,
            // the other test, counts the memory at once.)
            let pending = made.iter().filter(|m: &&(usize, crate::RawChunk, Kind)| m.2 == kind).count() as u64 * size;
            let got = if self.can_grow(kind, size + pending) {
                // SAFETY: the index was reserved and the growth check above passed for this chunk.
                unsafe { self.make_chunk(kind, size) }.map(|r| (r, kind))
            } else {
                Err(Error::OutOfMemory(kind))
            };
            let got = match got {
                Err(Error::OutOfMemory(_)) if kind == Kind::Vram && self.has_kind(Kind::GttWriteCombined) => {
                    self.log(&format!("VRAM full ({} MiB held), spilling pool chunk {idx} ({} MiB) to GTT write-combined",
                        self.held[0].load(Relaxed) >> 20, size >> 20));
                    // SAFETY: the same reserved index, now priced against the GTT-WC budget.
                    unsafe { self.make_chunk(Kind::GttWriteCombined, size) }.map(|r| (r, Kind::GttWriteCombined))
                }
                other => other,
            };
            match got {
                Ok((raw, k)) => made.push((idx, raw, k)),
                Err(e) => {
                    for (_, raw, _) in made {
                        // SAFETY: `raw` was made by `make_chunk` above and is not in flight yet.
                        unsafe { self.free_raw_chunk(raw) };
                    }
                    return Err(e);
                }
            }
        }
        Ok(made)
    }

    /// Kind of the physical chunk holding pool offset `offset`, if backed yet.
    pub fn pool_chunk_kind(&self, pool: Pool, offset: u64) -> Option<Kind> {
        let st = self.lock_state();
        let p = st.pools.get(&pool.0)?;
        p.backing.get((offset / p.chunk_size) as usize).copied().flatten().map(|b| b.1)
    }

    /// Give back the backing of pool chunks fully inside `[offset, offset+len)`
    /// (their views everywhere are unmapped, ranges stay reserved).
    /// The caller guarantees the GPU is done with them.
    pub fn pool_release(&self, pool: Pool, offset: u64, len: u64) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let st = self.lock_state();
        let cs = st.pools.get(&pool.0).ok_or(Error::UnknownBlock)?.chunk_size;
        let (first, last) = (offset.div_ceil(cs), (offset + len) / cs);
        let backed = |st: &State| -> Vec<u32> {
            st.pools.get(&pool.0).map_or(vec![], |p| (first..last).filter_map(|i| p.backing.get(i as usize).copied().flatten().map(|b| b.0)).collect())
        };
        let mut st = self.wait_for(st, |st| st.chunks_free(&backed(st)));
        let held = crate::span!("held pool_release");
        let p = st.pools.get_mut(&pool.0).ok_or(Error::UnknownBlock)?;
        let taken: Vec<(u32, Kind)> = (first..last).filter_map(|i| p.backing.get_mut(i as usize).and_then(|b| b.take())).collect();
        let (removed, claim) = self.carve_chunks(&mut st, &taken.iter().map(|t| t.0).collect::<Vec<_>>())?;
        for (c, k) in taken {
            self.used[k.index()].fetch_sub(cs, Relaxed);
            unsafe { self.destroy_chunk(&mut st, c) };
        }
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }

    /// Destroy a pool: unmap all its views and free its backing.
    pub fn destroy_pool(&self, pool: Pool) -> Result<()> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        let st = self.lock_state();
        let backed = |st: &State| -> Vec<u32> { st.pools.get(&pool.0).map_or(vec![], |p| p.backing.iter().flatten().map(|b| b.0).collect()) };
        let mut st = self.wait_for(st, |st| st.chunks_free(&backed(st)));
        let held = crate::span!("held destroy_pool");
        let p = st.pools.remove(&pool.0).ok_or(Error::UnknownBlock)?;
        let taken: Vec<(u32, Kind)> = p.backing.into_iter().flatten().collect();
        let (removed, claim) = self.carve_chunks(&mut st, &taken.iter().map(|t| t.0).collect::<Vec<_>>())?;
        for (c, k) in taken {
            self.used[k.index()].fetch_sub(p.chunk_size, Relaxed);
            unsafe { self.destroy_chunk(&mut st, c) };
        }
        st.blocks.remove(&p.block);
        drop(held);
        drop(st);
        self.finish_unmap(&removed, claim);
        Ok(())
    }
}
