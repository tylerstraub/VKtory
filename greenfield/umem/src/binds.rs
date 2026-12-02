//! Sparse binds ordered on the GPU against the work that reads title memory.
//!
//! Port of vkd3d-proton's `d3d12_command_queue_flush_sparse` (libs/vkd3d/command.c:26335-26385):
//! a sparse bind waits on the queue's submission timeline for the work submitted before it and
//! signals the timeline, and later submissions wait for that signal, so a mapping change
//! never lands under a running read. The D3D12 path's counterpart is victory-gpu tiles.rs:
//! `UpdateTileMappings` goes on the queue, "so the mapping is ahead of the copy on the queue".
//!
//! Here: each flush is one `vkQueueBindSparse` on umem's sparse queue. It waits for
//! - the flush before it (`tl`, the previous number): binds of one range change it in order,
//!   which the spec leaves to the application across batches;
//! - the reader's timeline (vkback's, `set_reader_timeline`) at the last value submitted
//!   (`reader_submitted`): the graphics and compute work that may still read the pages.
//!
//! and signals `tl` with its number. Every submission that reads title memory waits for `tl` at
//! `bind_wait()`. The reader publishes a value only after its vkQueueSubmit returned, and a
//! submission waits only for flushes queued before it, so the two never wait on each other.
//!
//! Kept from vkd3d: the total order (flush after the work before it, work after the flush), the
//! ALL_COMMANDS wait stage. Left out: vkd3d flushes at each UpdateTileMappings call; umem queues
//! binds and flushes once per reader submission (`bind_wait`), when a range is changed twice
//! (`queue_range`), at `MAX_PENDING` binds and before memory is freed (`bury`), which cuts the CPU
//! work of ~1,380 flushes a second (perf-spikes.md hand-off 6). Nothing waits on the CPU: memory
//! that was bound is freed once `tl` passed the flush that unbound it and the reader's timeline
//! passed every value it may have recorded work for when the chunk died (`reader_reserve`, `reap`).
//! The second condition is vkd3d-proton's heap rule (a heap goes only once the GPU is past every
//! submission that names it). The flush alone covers only work *submitted* before it: vkback
//! records on its renderer and submits on its submission thread, and what it reaches through a
//! chunk's own memory, not the windows (linear textures bound in place), would read
//! freed memory when such a batch went out after the free (umem-binds.md residual; devlost-3 found
//! no instance in a run, the device losses of 2026-11-27 were fresh arena memory, device-loss.md).
//!
//! A flush is two steps (streaming-4): `prepare`, under the state lock, takes the queued binds into a
//! numbered batch in `outbox`; `send`, without it, makes the vkQueueBindSparse calls in number order
//! (`sending` is the queue's external synchronisation). The mapping operations send what they
//! prepared once they returned (`send_after`); a reader's `bind_wait` prepares and sends everything
//! before it returns a number. `dirty` stays set until every prepared batch is sent, and is cleared
//! only under the state lock with nothing pending, so a reader never takes a number without the
//! lock while a batch it must wait for is unsent (umem-binds.md, "Flushes outside the state lock").

use crate::{bindlog, Memory, Result, State, WIN_SHIFT};
use ash::vk;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

/// Binds queued before a flush is forced (one vkQueueBindSparse carries them all).
const MAX_PENDING: usize = 1024;

/// `UMEM_BIND_MERGE` (ab, default on; `0` = off). Owner: streaming-4. Reason: RADV's
/// vkQueueBindSparse costs ~40 us per SparseMemoryBind in the streaming dip, and an unbind that
/// splits a range costs O(ranges bound in the buffer): 64 x 64 KiB unbinds 73 ms per call against
/// 0.05 ms for one 4 MiB unbind with 131k ranges bound (tests/sparse_cost_probe.rs). With it, a
/// flush sends each window's binds sorted by offset, adjacent ones merged into one bind (same
/// memory, contiguous offsets, or both unbinds). The ranges of one batch never overlap
/// (`queue_bind`), so neither the sort nor the merge changes what the batch does, and batches keep
/// their order. Off: one SparseMemoryBind per queued piece, as before. Removal: once an ABBA has
/// shown it in the game (streaming.md, hand-off 4), the switch goes and merging stays. Runtime
/// switch (`crate::switches`): read once per flush, and a merged and an unmerged flush bind the same.
pub(crate) static MERGE: crate::switches::Switch = crate::switches::Switch::new("UMEM_BIND_MERGE", crate::switches::Kind::Flag, 1);

/// Sorts one window's binds by offset and merges adjacent ones (`merge`): the next starts where
/// the last ends, with the same memory at the next memory offset, or both are unbinds. The
/// caller guarantees the binds don't overlap (a batch's ranges never do).
///
/// Port of vkd3d-proton's `vkd3d_compact_sparse_bind_ranges` (libs/vkd3d/command.c:25969): the
/// same rule (next tile, same memory, `vk_offset` contiguous `|| !vk_memory`). Deviation: vkd3d
/// merges in the order the binds came; umem sorts first, since the title's pool views and carves
/// queue neighbours out of order (a carve walks its mappings backwards). Safe for the same reason
/// vkd3d's batch is: its hazard tracker (`d3d12_command_queue_register_sparse_hazard`) flushes
/// before a tile is bound twice, as `queue_bind` does for a range, so no two binds of a batch
/// overlap and their order within it does not matter.
pub(crate) fn merge_adjacent(binds: &mut Vec<vk::SparseMemoryBind>) {
    binds.sort_unstable_by_key(|b| b.resource_offset);
    let mut out: Vec<vk::SparseMemoryBind> = Vec::with_capacity(binds.len());
    for b in binds.drain(..) {
        if let Some(l) = out.last_mut() {
            let null = vk::DeviceMemory::null();
            if l.resource_offset + l.size == b.resource_offset && l.memory == b.memory && l.flags == b.flags
                && (b.memory == null || l.memory_offset + l.size == b.memory_offset) {
                l.size += b.size;
                continue;
            }
        }
        out.push(b);
    }
    *binds = out;
}

pub(crate) struct Order {
    /// Signalled by each flush with its number.
    tl: vk::Semaphore,
    /// Number of the last flush accepted by the sparse queue.
    queued: AtomicU64,
    /// Number of the last flush prepared (`prepare`, under the state lock); `queued <= taken`,
    /// the ones between wait in `outbox`.
    taken: AtomicU64,
    /// Binds are queued, or a flush is prepared and not sent (read without the state lock by
    /// `bind_wait`). Cleared only under the state lock, with nothing pending and `queued == taken`.
    dirty: AtomicBool,
    /// Flushes prepared under the state lock, in number order, sent by `send` without it.
    outbox: Mutex<VecDeque<Batch>>,
    /// Held while a flush's vkQueueBindSparse runs: the sparse queue's external synchronisation,
    /// and the number order of the calls.
    sending: Mutex<()>,
    /// The reader's timeline semaphore (raw handle, 0 = none) and the last value it submitted.
    reader: AtomicU64,
    reader_submitted: AtomicU64,
    /// The highest reader timeline value work recorded so far (submitted or not) will signal
    /// (`reader_reserve`).
    reader_reserved: AtomicU64,
    /// The bind sender thread (`Memory::start_bind_sender`), woken whenever binds are queued.
    sender: std::sync::OnceLock<std::thread::Thread>,
}

/// A chunk's Vulkan objects, freed once its unbinding flush ran (`reap`).
pub(crate) struct Dead {
    pub(crate) after: u64,
    /// The reader timeline value to pass before the memory goes (`reader_reserved` at `bury`).
    pub(crate) reader_after: u64,
    pub(crate) raw: crate::RawChunk,
}

/// Sends the flushes a mapping operation prepared when it returns (`Memory::send_after`).
pub(crate) struct SendAfter<'a>(&'a Memory);

impl Drop for SendAfter<'_> {
    fn drop(&mut self) {
        {
            let o = self.0.order();
            // The sender thread sends it (it was woken when the flush was prepared): the title's
            // mapping thread does not wait in vkQueueBindSparse.
            if o.sender.get().is_some() { return; }
            if o.queued.load(Ordering::Acquire) != o.taken.load(Ordering::Acquire) {
                self.0.send(false);
            }
        }
    }
}

/// A flush prepared under the state lock (`prepare`) and sent without it (`send`).
pub(crate) struct Batch {
    n: u64,
    groups: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>,
    waits: Vec<vk::Semaphore>,
    wvals: Vec<u64>,
    /// The reader timeline value it waits for, binds queued and sent (the bind log).
    after: u64,
    queued: usize,
    sent: usize,
}

// SAFETY: plain Vulkan handles and values, used by one thread at a time (`sending`).
unsafe impl Send for Batch {}

impl Order {
    pub(crate) fn new(device: &ash::Device) -> Result<Order> {
        let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let tl = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None)? };
        Ok(Order { tl, queued: 0.into(), taken: 0.into(), dirty: false.into(), outbox: Mutex::new(VecDeque::new()), sending: Mutex::new(()), reader: 0.into(), reader_submitted: 0.into(), reader_reserved: 0.into(), sender: Default::default() })
    }

    /// # Safety
    ///
    /// `device` must be the one that made `self.tl`, and no queue may still use the semaphore.
    pub(crate) unsafe fn destroy(&self, device: &ash::Device) {
        // SAFETY: `tl` came from `device.create_semaphore` and the caller has drained the queues.
        unsafe { device.destroy_semaphore(self.tl, None) };
    }

    /// Binds were queued, or a flush prepared (under the state lock): the sender thread, if there is
    /// one, takes them (`Memory::start_bind_sender`; unpark is a lock-free flag, no wait).
    fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
        if let Some(t) = self.sender.get() { t.unpark(); }
    }

    /// The flush number a reader may wait for without the state lock, or None: binds are queued or
    /// a flush is prepared and not sent, so the reader prepares and sends (`bind_wait`).
    fn published(&self) -> Option<u64> {
        (!self.dirty.load(Ordering::Acquire)).then(|| self.queued.load(Ordering::Acquire))
    }

    /// A rejected bind leaves the page table and the CPU's mapping state out of agreement.
    /// End the run before publishing a value that would let dependent work use those mappings.
    fn finish_bind(&self, n: u64, binds: usize, result: ash::prelude::VkResult<()>) {
        if let Err(error) = result {
            let last = self.queued.load(Ordering::Acquire);
            // stderr lands in the run's log.txt. _exit bypasses the cleanup that can wait for
            // missing timeline values, and avoids Wine's handling of SIGABRT on Unix threads.
            let _ = writeln!(std::io::stderr(),
                "umem: vkQueueBindSparse failed for batch {n} ({binds} binds): {error:?}; last submitted batch {last}; ending the run");
            unsafe { libc::_exit(libc::EXIT_FAILURE) };
        }
        self.queued.store(n, Ordering::Release);
    }

    /// Flush `n` was handed to the queue and nothing else is pending (under the state lock): its
    /// number first, then the flag, so a reader that sees the flag clear finds the number
    /// (`published`). The other order let a reader on another thread take the previous number
    /// during the 2-7 ms call and submit work the flush's unbinds did not wait for (streaming.md,
    /// hand-off 4). The caller checked that every prepared flush is sent (`queued == taken`).
    fn publish(&self, n: u64) {
        self.queued.store(n, Ordering::Release);
        self.dirty.store(false, Ordering::Release);
    }
}

/// `UMEM_LAZY_UNBIND=1` (kept user option, default off; `UMEM_STRICT=1` forces it off; read once).
/// Owner: title-waits (row 6s4), user decision 2026-11-29. Unview leaves the range bound on the GPU
/// (the CPU side is unmapped as always) and notes it stale; a bind of the range within
/// `UMEM_LAZY_UNBIND_MS` replaces it (one bind instead of an unbind and a bind), else the sender
/// unbinds it when the window ends (`Memory::expire_stale`), and always before the chunk range it
/// names is freed or handed to another allocation (`Memory::unbind_stale`, from `free_piece` and
/// `destroy_chunk`). Guarantee: no GPU address points at freed memory or at memory another
/// allocation got, and an unview is undone on the GPU within the window. Deviation from the console: a GPU read
/// of an unviewed range sees the page that was there instead of faulting; a stray GPU write through it
/// lands in that pool page (which may be viewed elsewhere again) instead of faulting: it hides faults
/// like the m2 device loss. Never for debugging, crash hunts or picture gates. Reason: the title's
/// page remaps unbind ~248k 64 KiB ranges per 45 s of boat stream-in, 55 % rebound later at the same
/// address (twait b1); each sparse op costs ~30-56 us in RADV's VA ioctls.
pub(crate) fn lazy_unbind_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UMEM_LAZY_UNBIND").is_ok_and(|v| v.trim() == "1")
            && !std::env::var("UMEM_STRICT").is_ok_and(|v| v.trim() == "1")
    })
}

/// `UMEM_LAZY_UNBIND_MS` (tune, default 1000; read once): how long an unviewed range may stay bound on
/// the GPU before the sender unbinds it (`Memory::expire_stale`). 0 = unbound at the sender's next
/// pass (a few ms): only the pairs of an unview and a bind of the same range in that time are saved.
pub(crate) fn lazy_unbind_window() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| std::env::var("UMEM_LAZY_UNBIND_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000)))
}

/// Drops the stale entries (`State::stale`) inside `[s, e)` (a bind replaces them: the pair of an unview
/// and this bind costs one VA operation), keeping the parts outside (made again now, unsampled).
fn drop_stale(st: &mut State, s: usize, e: usize) {
    let hits: Vec<(usize, crate::Stale)> = st.stale.range(..e).rev()
        .take_while(|(_, v)| v.end > s).map(|(&ss, v)| (ss, v.clone())).collect();
    let now = std::time::Instant::now();
    for (ss, v) in hits {
        st.stale.remove(&ss);
        st.stats.unbinds_saved += 1;
        if ss < s {
            st.stale.insert(ss, crate::Stale { end: s, sample: None, made: now, ..v.clone() });
            st.stale_age.push_back((now, ss));
        }
        if v.end > e {
            st.stale.insert(e, crate::Stale { chunk_off: v.chunk_off + (e - ss) as u64, sample: None, made: now, ..v });
            st.stale_age.push_back((now, e));
        }
    }
}


impl Memory {
    fn order(&self) -> &Order { &self.order }

    /// Starts umem's bind sender thread (`umem-binds`, once). Why: in the boat cutscenes'
    /// stream-in the binds the title queues between two submissions were sent by the next submission's
    /// `bind_wait`, on vkback's submission thread: vkQueueBindSparse held it 1.3-2.0 s per 5 s (RADV makes the
    /// VA updates inside the call, 0.5-2.4 ms an op, mostly off the CPU), and Execute end -> submitted reached
    /// p99 120-140 ms (learnings stream-spikes.md). The title's mapping threads stop making the call too
    /// (`SendAfter`). It was the A/B switch `UMEM_BIND_SENDER`, removed in the merge (rule 28; stream-spikes
    /// ABBA: Execute end -> submitted p90 2.7-6.8 against 10-17.5 ms, p99 58-84 against 104-108 ms). It
    /// prepares and sends queued binds whenever `queue_bind` or a burial woke it, so the bind calls run
    /// beside the renderer and the submission thread instead of inside a submission (`bind_wait` still
    /// prepares and sends whatever is left, and waits for a call in flight). Order is unchanged: the
    /// same `prepare` numbers the flushes, `send` makes the calls in number order under `sending`, and
    /// a flush's reader wait is the reader value submitted when it was prepared, as for a flush a
    /// mapping operation prepares. Holds the memory weakly: the thread ends with it.
    pub fn start_bind_sender(self: &std::sync::Arc<Self>) {
        let o = self.order();
        if o.sender.get().is_some() { return; }
        let weak = std::sync::Arc::downgrade(self);
        let t = std::thread::Builder::new().name("umem-binds".into()).spawn(move || loop {
            {
                let Some(m) = weak.upgrade() else { return };
                let o = m.order();
                if lazy_unbind_on() {
                    let mut st = crate::lockwait::lock(&m.state).unwrap();
                    m.expire_stale(&mut st);
                }
                if o.published().is_none() {
                    {
                        let mut st = crate::lockwait::lock(&m.state).unwrap();
                        m.flush_binds(&mut st);
                    }
                    m.send(true);
                    continue; // what was queued during the call goes in the next one, without a park
                }
            }
            // Woken by `mark_dirty`; the timeout only bounds a missed wake-up.
            std::thread::park_timeout(std::time::Duration::from_millis(20));
        });
        match t {
            Ok(h) => { let _ = o.sender.set(h.thread().clone()); self.log("umem: bind sender thread started"); }
            Err(e) => self.log(&format!("umem: bind sender thread not started ({e}): binds go out with the submissions")),
        }
    }

    /// The renderer's timeline: binds wait for it (at `reader_submitted`) before they change pages.
    /// Null unregisters it; the reader does so before destroying the semaphore.
    pub fn set_reader_timeline(&self, sem: vk::Semaphore) {
        self.order().reader.store(vk::Handle::as_raw(sem), Ordering::Release);
    }

    /// The reader submitted work signalling `value` on its timeline (call after vkQueueSubmit returned).
    pub fn reader_submitted(&self, value: u64) {
        self.order().reader_submitted.fetch_max(value, Ordering::AcqRel);
    }

    /// Everything the reader recorded so far, or records until its next call, signals at most
    /// `value` on its timeline once submitted. Called before recording on (vkback: `serial + 1`,
    /// at each serial step). A chunk dying now keeps its memory until the timeline passed it.
    pub fn reader_reserve(&self, value: u64) {
        self.order().reader_reserved.fetch_max(value, Ordering::AcqRel);
    }

    /// What a submission that touches title memory waits for (stage ALL_COMMANDS): umem's bind
    /// timeline at the last flush, after flushing what is queued. None: nothing to wait for.
    pub fn bind_wait(&self) -> Option<(vk::Semaphore, u64)> {
        let o = self.order();
        let n = match o.published() {
            Some(n) => n,
            None => {
                // Prepared under the lock (what is queued now goes into a flush numbered after every
                // earlier one), sent without it; `send` returns once every flush prepared so far is
                // on the queue, this one included, so the number covers every bind queued before.
                {
                    let mut st = crate::lockwait::lock(&self.state).unwrap();
                    self.flush_binds(&mut st);
                }
                self.send(true);
                o.queued.load(Ordering::Acquire)
            }
        };
        (n > 0).then_some((o.tl, n))
    }

    /// vkQueueSubmit of `cbs` after the binds queued so far (`bind_wait`, stage ALL_COMMANDS),
    /// signalling `signal` (a timeline value); a value of the reader's timeline is published
    /// (`reader_submitted`) once the call returned. The single path for every submission that
    /// touches title memory; the caller holds its queue's lock.
    pub fn queue_submit(&self, queue: vk::Queue, cbs: &[vk::CommandBuffer], signal: Option<(vk::Semaphore, u64)>, fence: vk::Fence) -> ash::prelude::VkResult<()> {
        let w = self.bind_wait();
        let (ws, wv) = match w { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
        let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
        let (ss, sv) = match signal { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let si = vk::SubmitInfo::default().command_buffers(cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&ss).push_next(&mut tsi);
        unsafe { self.device.queue_submit(queue, &[si], fence)? };
        if let Some((s, v)) = signal {
            let o = self.order();
            if o.reader.load(Ordering::Acquire) == vk::Handle::as_raw(s) { self.reader_submitted(v); }
        }
        Ok(())
    }

    /// Waits on the CPU until every queued bind ran (tests, teardown). False on timeout.
    pub fn wait_binds(&self, timeout_ns: u64) -> bool {
        let Some((tl, n)) = self.bind_wait() else { return true };
        let (s, v) = ([tl], [n]);
        unsafe { self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), timeout_ns) }.is_ok()
    }

    /// Queue a sparse bind (or unbind, `memory == NULL`) of a title range, split at window borders.
    pub(crate) fn queue_bind(&self, st: &mut State, start: usize, len: u64, memory: vk::DeviceMemory, moff: u64) -> Result<()> {
        if memory != vk::DeviceMemory::null() && !st.stale.is_empty() {
            drop_stale(st, start, start + len as usize);
        }
        let (mut s, e) = (start as u64, start as u64 + len);
        // A range bound twice in one batch is undefined (VUID-VkBindSparseInfo-pBufferBinds): the
        // earlier binds go first, in a flush of their own. Except (`coalesce`) when the earlier one
        // is exactly this range: it is replaced (pending ranges never overlap each other, so the
        // last one starting before `e` is the only one that can).
        let overlap = st.pending_ranges.range(..e).next_back().filter(|(_, &pe)| pe > s).map(|(&ps, &pe)| (ps, pe));
        // A pending bind or unbind of exactly the same range is replaced: the GPU never sees the
        // state in between, since the flush still comes before the next reader submission.
        if overlap == Some((s, e)) {
            self.drop_pending(st, s, e);
            bindlog::coalesced(s, e - s);
        } else if overlap.is_some() || st.pending.len() >= MAX_PENDING {
            let _t = if overlap.is_some() { crate::span!("bind flush: range changed twice") } else { crate::span!("bind flush: batch full") };
            self.flush_binds(st);
        }
        st.pending_ranges.insert(s, e);
        while s < e {
            let idx = s >> WIN_SHIFT;
            let hi = e.min((idx + 1) << WIN_SHIFT);
            let w = self.window(st, idx)?;
            bindlog::bind(s, hi - s, memory != vk::DeviceMemory::null());
            st.pending.push((w.buffer, vk::SparseMemoryBind { resource_offset: s - (idx << WIN_SHIFT), size: hi - s,
                memory, memory_offset: if memory == vk::DeviceMemory::null() { 0 } else { moff + (s - start as u64) },
                flags: vk::SparseMemoryBindFlags::empty() }));
            s = hi;
        }
        self.order().mark_dirty();
        Ok(())
    }

    /// Removes the queued binds of exactly `[s, e)` (`queue_bind` replaces them).
    fn drop_pending(&self, st: &mut State, s: u64, e: u64) {
        st.pending_ranges.remove(&s);
        let mut idx = s >> WIN_SHIFT;
        while idx << WIN_SHIFT < e {
            if let Some(w) = st.windows.get(&idx).map(|w| w.buffer) {
                let (lo, hi) = (s.max(idx << WIN_SHIFT) - (idx << WIN_SHIFT), e.min((idx + 1) << WIN_SHIFT) - (idx << WIN_SHIFT));
                st.pending.retain(|(b, bind)| !(*b == w && bind.resource_offset >= lo && bind.resource_offset + bind.size <= hi));
            }
            idx += 1;
        }
    }

    /// Prepares a flush of the queued binds (`prepare`); `send` hands it to the sparse queue.
    pub(crate) fn flush_binds(&self, st: &mut State) { self.prepare(st, false) }

    /// Prepares the flush of the queued binds under the state lock: numbered after every earlier
    /// flush, waiting for the one before it and for the reader's work submitted so far, into
    /// `outbox`. `force`: a flush even with nothing queued (`bury`: its number then also covers
    /// the reader's work submitted before the burial). No Vulkan call here: vkQueueBindSparse
    /// takes ~40 us per bind on RADV and 2-7 ms a call, and it ran under the state lock that the
    /// title's mapping threads wait for (int/p4 boat: 100-545 ms of calls per 60 presents, the
    /// threads' waits at pool_view's lock 0.3-3.4 s). `send` makes the calls, without the lock.
    fn prepare(&self, st: &mut State, force: bool) {
        let o = self.order();
        {
            let _t = crate::span!("bind flush: reap");
            self.reap(st);
        }
        if st.pending.is_empty() && !force {
            // Nothing queued: the flag may go once every prepared flush was sent (each publish
            // runs under this lock, after the check).
            let taken = o.taken.load(Ordering::Acquire);
            if o.queued.load(Ordering::Acquire) == taken {
                o.publish(taken);
            }
            return;
        }
        let pending = std::mem::take(&mut st.pending);
        st.pending_ranges.clear();
        let mut groups: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        let queued = pending.len();
        for (b, bind) in pending {
            match groups.iter_mut().find(|g| g.0 == b) { Some(g) => g.1.push(bind), None => groups.push((b, vec![bind])) }
        }
        if MERGE.on() { for g in &mut groups { merge_adjacent(&mut g.1); } }
        let sent: usize = groups.iter().map(|g| g.1.len()).sum();
        let n = o.taken.load(Ordering::Acquire) + 1;
        let reader = o.reader.load(Ordering::Acquire);
        let after = o.reader_submitted.load(Ordering::Acquire);
        let mut waits = vec![];
        let mut wvals = vec![];
        if n > 1 { waits.push(o.tl); wvals.push(n - 1); }
        if reader != 0 && after > 0 { waits.push(<vk::Semaphore as vk::Handle>::from_raw(reader)); wvals.push(after); }
        // Number and outbox change together under the state lock, so the outbox is in number order.
        o.taken.store(n, Ordering::Release);
        o.mark_dirty();
        crate::lockwait::lock(&o.outbox).unwrap().push_back(Batch { n, groups, waits, wvals, after, queued, sent });
        st.stats.bind_flushes += 1;
        st.stats.binds_queued += queued as u64;
        st.stats.binds_sent += sent as u64;
    }

    /// Hands the prepared flushes to the sparse queue in number order, without the state lock (the
    /// caller must not hold it). `wait`: block until every flush prepared so far is sent (readers,
    /// `bind_wait`); else return at once if another thread is sending (the mapping operations, whose
    /// flushes then go out with that thread's or the next reader's). Then, under the state lock,
    /// the flag is cleared if nothing is pending and everything prepared is sent.
    pub(crate) fn send(&self, wait: bool) {
        let o = self.order();
        {
            let _s = if wait {
                crate::lockwait::lock(&o.sending).unwrap()
            } else {
                match o.sending.try_lock() { Ok(g) => g, Err(_) => return }
            };
            loop {
                let Some(b) = crate::lockwait::lock(&o.outbox).unwrap().pop_front() else { break };
                let infos: Vec<_> = b.groups.iter().map(|(buf, v)| vk::SparseBufferMemoryBindInfo::default().buffer(*buf).binds(v)).collect();
                let (sig, svals) = ([o.tl], [b.n]);
                let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&b.wvals).signal_semaphore_values(&svals);
                let bi = [vk::BindSparseInfo::default().wait_semaphores(&b.waits).buffer_binds(&infos).signal_semaphores(&sig).push_next(&mut tsi)];
                let r = {
                    let _t = crate::span!("bind flush: vkQueueBindSparse");
                    unsafe { self.device.queue_bind_sparse(self.sparse_queue, &bi, vk::Fence::null()) }
                };
                o.finish_bind(b.n, b.sent, r);
                bindlog::flushed(infos.len(), b.n, b.after, b.queued, b.sent);
            }
        }
        if o.published().is_none() {
            let st = crate::lockwait::lock(&self.state).unwrap();
            let taken = o.taken.load(Ordering::Acquire);
            if st.pending.is_empty() && o.queued.load(Ordering::Acquire) == taken {
                o.publish(taken);
            }
        }
    }

    /// For the mapping operations: sends what they prepared once they return (`send(false)`), after
    /// their state lock guard is gone (declare it before the guard).
    pub(crate) fn send_after(&self) -> SendAfter<'_> { SendAfter(self) }

    /// Teardown: prepared flushes not sent are dropped (they name windows and chunks about to go).
    pub(crate) fn drop_unsent(&self) {
        crate::lockwait::lock(&self.order().outbox).unwrap().clear();
    }

    /// Frees a chunk's Vulkan objects once the GPU is past everything queued so far (its unbinds,
    /// and the reader's work submitted before them).
    pub(crate) unsafe fn bury(&self, st: &mut State, raw: crate::RawChunk) {
        // The flush that carries the unbinds queued so far (sent by the next `send`).
        self.prepare(st, true);
        let o = self.order();
        let after = o.taken.load(Ordering::Acquire);
        let reader_after = o.reader_reserved.load(Ordering::Acquire);
        st.graveyard.push(Dead { after, reader_after, raw });
    }

    /// Frees the buried chunks whose flush ran and whose reader work is done (`reader_reserve`).
    pub(crate) fn reap(&self, st: &mut State) {
        let o = self.order();
        if st.graveyard.is_empty() { return; }
        let done = unsafe { self.device.get_semaphore_counter_value(o.tl) }.unwrap_or(0);
        // No reader registered: nothing records against umem's memory (tests, teardown).
        let reader = o.reader.load(Ordering::Acquire);
        let read = if reader == 0 { u64::MAX } else {
            unsafe { self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(reader)) }.unwrap_or(0)
        };
        let (dead, kept) = std::mem::take(&mut st.graveyard).into_iter().partition(|d| d.after <= done && d.reader_after <= read);
        st.graveyard = kept;
        for d in dead {
            bindlog::line(format_args!("chunk freed mem={:#x}", vk::Handle::as_raw(d.raw.memory)));
            // SAFETY: the GPU is past the chunk's unbinds and the reader's work, and the graveyard was the last to name it.
            unsafe { self.free_raw_chunk(d.raw) };
        }
    }

    /// Chunks whose memory is kept for the GPU (`bury`), not freed yet (tests, diagnostics).
    pub fn buried(&self) -> usize { crate::lockwait::lock(&self.state).unwrap().graveyard.len() }

    /// Teardown: everything buried is freed.
    ///
    /// # Safety
    ///
    /// The device must be idle: no submission may still use these buffers or memories. `st` must be
    /// the state this `Order` was made with.
    pub(crate) unsafe fn reap_all(&self, st: &mut State) {
        for d in st.graveyard.drain(..) {
            // SAFETY: the device is idle per contract and the graveyard was the last to name the chunk.
            unsafe { self.free_raw_chunk(d.raw) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn b(off: u64, size: u64, mem: u64, moff: u64) -> vk::SparseMemoryBind {
        vk::SparseMemoryBind { resource_offset: off, size, memory: vk::DeviceMemory::from_raw(mem), memory_offset: moff,
            flags: vk::SparseMemoryBindFlags::empty() }
    }

    fn order() -> Order {
        Order { tl: vk::Semaphore::null(), queued: 0.into(), taken: 0.into(), dirty: false.into(), outbox: Mutex::new(VecDeque::new()), sending: Mutex::new(()), reader: 0.into(), reader_submitted: 0.into(), reader_reserved: 0.into(), sender: Default::default() }
    }

    #[test]
    fn rejected_sparse_bind_ends_the_run_without_advancing_the_timeline() {
        const CHILD: &str = "SPARSE_BIND_TEST_ERROR";
        if let Ok(raw) = std::env::var(CHILD) {
            let order = order();
            order.taken.store(2, Ordering::Release);
            order.mark_dirty();
            order.finish_bind(1, 3, Ok(()));
            assert_eq!(order.queued.load(Ordering::Acquire), 1);
            assert_eq!(order.published(), None);
            let error = vk::Result::from_raw(raw.parse().unwrap());
            order.finish_bind(2, 4, Err(error));
            panic!("a rejected sparse bind returned to the submission loop");
        }

        let exe = std::env::current_exe().unwrap();
        for error in [vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, vk::Result::ERROR_DEVICE_LOST] {
            let output = std::process::Command::new(&exe)
                .args(["--exact", "binds::tests::rejected_sparse_bind_ends_the_run_without_advancing_the_timeline", "--nocapture"])
                .env(CHILD, error.as_raw().to_string())
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(libc::EXIT_FAILURE), "{stderr}");
            let expected = format!("batch 2 (4 binds): {error:?}; last submitted batch 1");
            assert!(stderr.contains(&expected), "{stderr}");
        }
    }

    /// The interleaving of a flush on one thread (binds queued, the flush's call, its publish) with a
    /// reader's `bind_wait` on another: while the call runs, the reader must not get a number without
    /// the lock, and after the publish it must get the flush's own.
    #[test]
    fn a_reader_never_skips_a_flush_in_its_call() {
        let o = order();
        assert_eq!(o.published(), Some(0));
        o.mark_dirty(); // queue_bind
        assert_eq!(o.published(), None, "binds queued: the reader flushes them under the lock");
        // flush: pending taken, vkQueueBindSparse running (the state lock held) ...
        assert_eq!(o.published(), None, "during the call the reader waits for the lock, not for flush 0");
        o.publish(1);
        assert_eq!(o.published(), Some(1));
        // Readers on other threads: whenever the flag reads clear, the number is the published one.
        let o = std::sync::Arc::new(order());
        let w = o.clone();
        let writer = std::thread::spawn(move || {
            for n in 1..=20_000u64 {
                w.mark_dirty();
                w.publish(n);
            }
        });
        let mut last = 0;
        while !writer.is_finished() {
            if let Some(n) = o.published() {
                assert!(n >= last, "published numbers go backwards: {n} after {last}");
                last = n;
            }
        }
        writer.join().unwrap();
        assert_eq!(o.published(), Some(20_000));
    }

    #[test]
    fn merges_only_contiguous_offsets_of_one_memory() {
        let mut v = vec![b(0x20, 0x10, 1, 0x120), b(0x00, 0x10, 1, 0x100), b(0x10, 0x10, 1, 0x110), // one run, out of order
            b(0x30, 0x10, 1, 0x200), // title-contiguous, memory not
            b(0x40, 0x10, 2, 0x210), // other memory
            b(0x60, 0x10, 0, 0), b(0x50, 0x10, 0, 0), b(0x70, 0x10, 0, 0x999), // unbinds merge whatever the offset
            b(0x90, 0x10, 0, 0)]; // a gap
        merge_adjacent(&mut v);
        let got: Vec<_> = v.iter().map(|x| (x.resource_offset, x.size, x.memory.as_raw(), x.memory_offset)).collect();
        assert_eq!(got, vec![(0x00, 0x30, 1, 0x100), (0x30, 0x10, 1, 0x200), (0x40, 0x10, 2, 0x210), (0x50, 0x30, 0, 0), (0x90, 0x10, 0, 0)]);
    }
}
