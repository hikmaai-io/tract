use num_traits::Zero;

use crate::buffer_cache::{self, Slot};
use crate::{TractError, TractResult};
use std::alloc::*;
use std::collections::VecDeque;
use std::fmt::Display;
use std::hash::Hash;
use std::ptr::NonNull;
use std::ptr::null_mut;
use std::sync::Mutex;

crate::declare_knob!(
    global TRACT_BLOB_CACHE_BYTES,
    usize,
    0,
    "Bytes of freed tensor buffers of 32 KiB and more kept, for all threads, for later allocations of the same size class, four classes per doubling, sparing the page faults of fresh memory on every run at the cost of keeping that memory resident; 0, the default, frees them at once."
);

/// The smallest size class the freed-buffer cache keeps, the first one over the default reach of the
/// thread's [`buffer_cache`].
const MIN_CACHED_BLOB_BYTES: usize = 32 << 10;

/// Freed blocks in the buckets of [`Slot`], the last freed on top, each with its rank among all the
/// blocks freed.
struct FreeBlocks {
    buckets: Vec<VecDeque<(usize, u64)>>,
    bytes: usize,
    freed: u64,
}

static FREE_BLOCKS: Mutex<FreeBlocks> = Mutex::new(FreeBlocks::new());

impl FreeBlocks {
    const fn new() -> FreeBlocks {
        FreeBlocks { buckets: Vec::new(), bytes: 0, freed: 0 }
    }

    /// The address of the last block freed among those of `slot`.
    fn take(&mut self, slot: Slot) -> Option<usize> {
        let (address, _) = self.buckets.get_mut(slot.ix)?.pop_back()?;
        self.bytes -= slot.size;
        Some(address)
    }

    /// Keeps the block of `slot` at `address`, and takes out the first freed while there are more
    /// than `cap` bytes.
    fn put(&mut self, slot: Slot, address: usize, cap: usize) -> Vec<(usize, Layout)> {
        if self.buckets.len() <= slot.ix {
            self.buckets.resize_with(slot.ix + 1, VecDeque::new);
        }
        self.buckets[slot.ix].push_back((address, self.freed));
        self.freed += 1;
        self.bytes += slot.size;
        let mut evicted = vec![];
        while self.bytes > cap {
            let buckets = self.buckets.iter().enumerate();
            let first_freed = buckets.filter_map(|(ix, bucket)| Some((bucket.front()?.1, ix)));
            let Some((_, ix)) = first_freed.min() else { break };
            let Some((address, _)) = self.buckets[ix].pop_front() else { break };
            let layout = Slot::layout(ix);
            self.bytes -= layout.size();
            evicted.push((address, layout));
        }
        evicted
    }
}

/// The slot of a buffer that the freed-buffer cache serves.
fn cached_slot(layout: Layout) -> Option<Slot> {
    if TRACT_BLOB_CACHE_BYTES.get() == 0 {
        return None;
    }
    Slot::of(layout).filter(|slot| slot.size >= MIN_CACHED_BLOB_BYTES)
}

/// A block for `layout` and its size: a large one of its size class, kept or new, if the
/// freed-buffer cache is on, else one from the thread's [`buffer_cache`].
unsafe fn allocate_block(layout: Layout) -> (*mut u8, usize) {
    let Some(slot) = cached_slot(layout) else {
        return unsafe { buffer_cache::allocate(layout) };
    };
    let kept = FREE_BLOCKS.lock().ok().and_then(|mut free| free.take(slot));
    let data = kept.map(|address| address as *mut u8);
    (data.unwrap_or_else(|| unsafe { alloc(Slot::layout(slot.ix)) }), slot.size)
}

/// Gives a block back: large ones to the freed-buffer cache, the rest to the thread's
/// [`buffer_cache`], as well as those allocated at another size than their class's, before the
/// freed-buffer cache was on.
unsafe fn free_block(data: NonNull<u8>, layout: Layout) {
    let Some(slot) = cached_slot(layout).filter(|slot| slot.size == layout.size()) else {
        return unsafe { buffer_cache::release(data, layout) };
    };
    let address = data.as_ptr() as usize;
    let evicted = match FREE_BLOCKS.lock() {
        Ok(mut free) => free.put(slot, address, TRACT_BLOB_CACHE_BYTES.get()),
        Err(_) => vec![(address, layout)],
    };
    for (address, layout) in evicted {
        unsafe { dealloc(address as *mut u8, layout) };
    }
}

#[derive(Eq)]
pub struct Blob {
    layout: std::alloc::Layout,
    block: usize,
    data: *mut u8,
}

impl Default for Blob {
    #[inline]
    fn default() -> Blob {
        Blob::from_bytes(&[]).unwrap()
    }
}

impl Clone for Blob {
    #[inline]
    fn clone(&self) -> Self {
        Blob::from_bytes_alignment(self, self.layout.align()).unwrap()
    }
}

impl Drop for Blob {
    #[inline]
    fn drop(&mut self) {
        if let Some(data) = NonNull::new(self.data) {
            unsafe { free_block(data, self.block_layout()) }
        }
    }
}

impl PartialEq for Blob {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.as_bytes() == other.as_bytes()
    }
}

impl Hash for Blob {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.layout.align().hash(state);
        self.as_bytes().hash(state);
    }
}

impl Blob {
    #[inline]
    pub unsafe fn new_for_size_and_align(size: usize, align: usize) -> Blob {
        unsafe { Self::for_layout(Layout::from_size_align_unchecked(size, align)) }
    }

    #[inline]
    pub unsafe fn ensure_size_and_align(&mut self, size: usize, align: usize) {
        if size > self.layout.size() || align > self.layout.align() {
            if let Some(data) = NonNull::new(self.data) {
                unsafe { free_block(data, self.block_layout()) };
            }
            self.layout = unsafe { Layout::from_size_align_unchecked(size, align) };
            (self.data, self.block) = unsafe { allocate_block(self.layout) };
            assert!(!self.data.is_null());
        }
    }

    #[inline]
    pub unsafe fn for_layout(layout: Layout) -> Blob {
        let (mut data, mut block) = (null_mut(), 0);
        if layout.size() > 0 {
            (data, block) = unsafe { allocate_block(layout) };
            assert!(!data.is_null(), "failed to allocate {layout:?}");
        }
        Blob { layout, block, data }
    }

    fn block_layout(&self) -> Layout {
        unsafe { Layout::from_size_align_unchecked(self.block, self.layout.align()) }
    }

    #[inline]
    pub fn from_bytes(s: &[u8]) -> TractResult<Blob> {
        Self::from_bytes_alignment(s, 128)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.data.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.data.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn from_bytes_alignment(s: &[u8], alignment: usize) -> TractResult<Blob> {
        unsafe {
            let layout = Layout::from_size_align(s.len(), alignment)?;
            let blob = Self::for_layout(layout);
            if s.len() > 0 {
                std::ptr::copy_nonoverlapping(s.as_ptr(), blob.data, s.len());
            }
            Ok(blob)
        }
    }

    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl std::ops::DerefMut for Blob {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_bytes_mut()
    }
}

impl std::fmt::Display for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        assert!(self.data.is_null() == self.layout.size().is_zero());
        write!(
            fmt,
            "Blob of {} bytes (align @{}): {} {}",
            self.len(),
            self.layout.align(),
            String::from_utf8(
                self.iter()
                    .take(20)
                    .copied()
                    .flat_map(std::ascii::escape_default)
                    .collect::<Vec<u8>>()
            )
            .unwrap(),
            if self.len() >= 20 { "[...]" } else { "" }
        )
    }
}

impl std::fmt::Debug for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        <Self as Display>::fmt(self, fmt)
    }
}

impl TryFrom<&[u8]> for Blob {
    type Error = TractError;
    #[inline]
    fn try_from(s: &[u8]) -> Result<Blob, Self::Error> {
        Blob::from_bytes(s)
    }
}

unsafe impl Send for Blob {}
unsafe impl Sync for Blob {}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(size: usize) -> Slot {
        Slot::of(Layout::from_size_align(size, 64).unwrap()).unwrap()
    }

    #[test]
    fn last_freed_block_of_the_size_class_is_the_first_reused() {
        let mut free = FreeBlocks::new();
        assert!(free.put(slot(40_000), 1, 1 << 20).is_empty());
        assert!(free.put(slot(40_960), 2, 1 << 20).is_empty());
        assert!(free.put(slot(41_000), 3, 1 << 20).is_empty());
        assert_eq!(free.take(slot(39_000)), Some(2));
        assert_eq!(free.take(slot(39_000)), Some(1));
        assert_eq!(free.take(slot(39_000)), None);
        assert_eq!(free.take(slot(32_768)), None);
        assert_eq!(free.bytes, 49_152);
    }

    #[test]
    fn first_freed_blocks_go_when_the_cache_is_over_its_cap() {
        let mut free = FreeBlocks::new();
        let cap = 40_960 + 65_536;
        assert!(free.put(slot(65_536), 1, cap).is_empty());
        assert!(free.put(slot(40_960), 2, cap).is_empty());
        let evicted = free.put(slot(32_768), 3, cap);
        assert_eq!(evicted, [(1, Slot::layout(slot(65_536).ix))]);
        assert_eq!(free.bytes, 40_960 + 32_768);
        let evicted = free.put(slot(1 << 20), 4, cap);
        assert_eq!(evicted.iter().map(|(address, _)| *address).collect::<Vec<_>>(), [2, 3, 4]);
        assert_eq!(free.bytes, 0);
    }

    #[test]
    fn alignments_do_not_share_blocks() {
        let mut free = FreeBlocks::new();
        let wide = Slot::of(Layout::from_size_align(40_000, 128).unwrap()).unwrap();
        assert!(free.put(slot(40_000), 1, 1 << 20).is_empty());
        assert_eq!(free.take(wide), None);
    }
}
