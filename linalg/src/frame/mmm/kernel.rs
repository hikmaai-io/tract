use crate::frame::pack::PackedFormat;

use super::*;
use std::borrow::Cow;
use std::fmt::Debug;

use crate::LADatum;

pub trait MatMatMulKer: Clone + Debug + Send + Sync + 'static {
    type Acc: LADatum;
    fn name(&self) -> &str;
    fn kernel(&self, op: &[FusedKerSpec<Self::Acc>]) -> isize;
    fn mr(&self) -> usize;
    fn nr(&self) -> usize;

    /// Architecture this kernel is written for, `None` for the generic Rust every target
    /// builds. Declared by the leading arch ident of the kernel macros, the same ident that
    /// decides whether this build compiled the body.
    fn arch(&self) -> Option<crate::isa::Arch> {
        None
    }

    /// Whether the kernel computes its accumulator type by converting every operation to
    /// another type, for a machine whose hardware has none.
    fn emulated(&self) -> bool {
        false
    }

    /// The preference its author spelled out for this kernel, before the instruction-set
    /// default is added in. Zero for a kernel that claims nothing.
    fn boost(&self) -> isize;

    /// [`Self::boost`] plus the default owed to the instruction set the kernel was written
    /// for, [`crate::isa::LEVEL_BOOST`] per level. Selection reads this one.
    fn preference(&self) -> isize {
        self.boost() + self.isa().level() as isize * crate::isa::LEVEL_BOOST
    }

    #[allow(clippy::type_complexity)]
    fn packings(&self) -> &[(Box<dyn MMMInputFormat>, Box<dyn MMMInputFormat>)];
    fn stores(&self) -> Cow<'_, [DatumType]>;

    #[allow(unused_variables)]
    fn can_fuse(&self, spec: &FusedSpec) -> bool {
        true
    }

    /// Whether a machine with this instruction set can execute the kernel: its architecture is
    /// the one the kernel is written for (or the kernel is generic), and the set offers every
    /// feature the kernel declares. Takes the machine rather than reading the host, so one
    /// predicate serves dispatch and the cross-architecture audits.
    fn runnable_on(&self, isa: &crate::isa::IsaSet) -> bool {
        self.arch().is_none_or(|a| Some(a) == isa.arch()) && self.isa().satisfied_by(*isa)
    }

    fn runnable(&self) -> bool {
        self.built() && self.runnable_on(&crate::isa::native())
    }

    /// Whether this build compiled the kernel's body at all.
    fn built(&self) -> bool {
        true
    }

    /// What the instruction set must offer for this kernel to run here.
    fn isa(&self) -> crate::isa::IsaReq {
        crate::isa::IsaReq::ANY
    }

    /// Whether the border-tile store scratch should be laid out row-major
    /// (n contiguous) instead of the default column-major (mr contiguous).
    /// Set by kernels whose store has an aligned row-major bulk path.
    fn stores_row_major_tile(&self) -> bool {
        false
    }

    /// Whether the kernel reads in bits 16..24 of the packing of a product how many columns of the
    /// tile are live, 0 for all of them, and leaves the product out of the others. They are the
    /// columns that the panel of B was packed with.
    fn reads_live_columns(&self) -> bool {
        false
    }

    /// Whether the kernel, told of its live columns, stores no other: the tiles of the last columns
    /// then go straight to the output. Implies [`Self::reads_live_columns`].
    fn stores_live_columns(&self) -> bool {
        false
    }

    /// Whether the kernel reads in bits 8..16 of the packing of a product how many rows of the tile
    /// are live, 0 for all of them, and stores no other: the tiles of the last rows then go straight
    /// to the output.
    fn stores_live_rows(&self) -> bool {
        false
    }

    /// Whether the kernel reads in bit 24 of the packing of a product whether to prefetch the next
    /// panel of A. The bit is set on the first tile of its rows, if A was packed ahead of the
    /// product: the next panel is then likely still in memory.
    fn asks_for_next_panel(&self) -> bool {
        false
    }

    /// What a walk over the tiles of a product may set up once on its thread, rather than the
    /// kernel at each tile.
    fn thread_setup(&self) -> Option<ThreadSetup> {
        None
    }
}

/// State of the thread that costs about as much as a tile to set up, such as a configuration of AMX
/// tiles or the floating-point mode.
#[derive(Clone, Copy, Debug)]
pub struct ThreadSetup {
    /// Returns what `release` needs to restore the thread. Safe to call where the kernel is
    /// runnable, as is `release`.
    pub load: unsafe fn() -> u32,
    pub release: unsafe fn(u32),
}

/// A [`ThreadSetup`] loaded on the current thread, released when dropped.
pub(super) struct LoadedThreadSetup(ThreadSetup, u32);

impl LoadedThreadSetup {
    /// The kernel that declares `setup` must be runnable.
    pub(super) unsafe fn new(setup: ThreadSetup) -> Self {
        LoadedThreadSetup(setup, unsafe { (setup.load)() })
    }
}

impl Drop for LoadedThreadSetup {
    fn drop(&mut self) {
        unsafe { (self.0.release)(self.1) }
    }
}

type Kernel<Acc> = unsafe fn(&[FusedKerSpec<Acc>]) -> isize;

#[derive(Clone)]
pub struct DynKernel<const MR: usize, const NR: usize, Acc: LADatum> {
    pub name: String,
    pub kernel: Kernel<Acc>,
    /// Arch this kernel is written for, `None` for the generic Rust every target builds.
    pub arch: Option<crate::isa::Arch>,
    /// Reads true when the kernel emulates its accumulator type op by op, which is a fact
    /// about the running machine rather than the declaration: the generic f16 kernels are a
    /// real implementation on hardware that has f16 and an emulation on hardware that does not.
    pub emulated: fn() -> bool,
    pub packings: Vec<(Box<dyn MMMInputFormat>, Box<dyn MMMInputFormat>)>,
    pub stores: Vec<DatumType>,
    /// False when this build did not assemble the kernel's asm, its arch not being the one the
    /// kernel was written for. The kernel struct still exists, so it stays introspectable, but
    /// it is never runnable here and calling it bails.
    pub built: bool,
    /// What the instruction set must offer for this kernel to run here at all.
    pub isa: crate::isa::IsaReq,
    pub boost: fn() -> isize,
    pub can_fuse: fn(&FusedSpec) -> bool,
    pub row_major_store: bool,
    pub reads_live_columns: bool,
    pub asks_for_next_panel: fn() -> bool,
    pub stores_live_columns: bool,
    pub stores_live_rows: bool,
    pub thread_setup: Option<ThreadSetup>,
}

impl<const MR: usize, const NR: usize, Acc: LADatum> DynKernel<MR, NR, Acc> {
    pub fn new(
        name: &str,
        kernel: Kernel<Acc>,
        packing_a: PackedFormat,
        packing_b: PackedFormat,
    ) -> Self {
        let kernel = DynKernel {
            name: name.to_string(),
            kernel,
            arch: None,
            emulated: || false,
            packings: vec![],
            stores: vec![Acc::datum_type()],
            built: true,
            isa: crate::isa::IsaReq::ANY,
            boost: || 0,
            can_fuse: |_| true,
            row_major_store: false,
            reads_live_columns: false,
            asks_for_next_panel: || false,
            stores_live_columns: false,
            stores_live_rows: false,
            thread_setup: None,
        };
        kernel.with_packing(packing_a, packing_b)
    }

    /// Sets what the instruction set must offer for this kernel to run here — the `isa(..)` of
    /// the kernel macros. Runnability only, and it is a set of declared tokens, nothing runtime:
    /// a preference spelled here would also skip the kernel's tests. Use [`Self::with_boost`].
    pub fn with_isa(mut self, isa: crate::isa::IsaReq) -> Self {
        self.isa = isa;
        self
    }

    /// Sets the tie-break behind [`MatMatMulKer::preference`] — the `boost(..)` of the kernel
    /// macros, and the one place a runtime preference belongs.
    pub fn with_boost(mut self, f: fn() -> isize) -> Self {
        self.boost = f;
        self
    }

    pub fn with_packing(mut self, a: impl MMMInputFormat, b: impl MMMInputFormat) -> Self {
        self.packings.push((Box::new(a), Box::new(b)));
        self
    }

    pub fn with_packing_a(self, a: impl MMMInputFormat) -> Self {
        let b = self.regular_pack_b();
        self.with_packing(a, b)
    }

    pub fn regular_pack_a(&self) -> PackedFormat {
        *self.packings[0].0.clone().downcast::<PackedFormat>().unwrap()
    }

    pub fn regular_pack_b(&self) -> PackedFormat {
        *self.packings[0].1.clone().downcast::<PackedFormat>().unwrap()
    }

    pub fn with_can_fuse(self, can_fuse: fn(&FusedSpec) -> bool) -> Self {
        Self { can_fuse, ..self }
    }

    pub fn with_store<D: LADatum>(mut self) -> Self {
        self.stores.push(D::datum_type());
        self
    }

    /// Declares [`MatMatMulKer::reads_live_columns`].
    pub fn with_live_columns(self) -> Self {
        Self { reads_live_columns: true, ..self }
    }

    /// Declares [`MatMatMulKer::stores_live_columns`], and that it reads them.
    pub fn with_live_columns_store(self) -> Self {
        Self { reads_live_columns: true, stores_live_columns: true, ..self }
    }

    /// Declares [`MatMatMulKer::stores_live_rows`].
    pub fn with_live_rows_store(self) -> Self {
        Self { stores_live_rows: true, ..self }
    }

    /// Declares [`MatMatMulKer::asks_for_next_panel`], on the cores where `asks` returns true.
    pub fn with_next_panel(self, asks: fn() -> bool) -> Self {
        Self { asks_for_next_panel: asks, ..self }
    }

    /// Declares [`MatMatMulKer::thread_setup`].
    pub fn with_thread_setup(self, setup: ThreadSetup) -> Self {
        Self { thread_setup: Some(setup), ..self }
    }

    pub fn mmm(&self) -> Box<dyn MatMatMul> {
        Box::new(self.clone())
    }
}

impl<const MR: usize, const NR: usize, Acc: LADatum> Debug for DynKernel<MR, NR, Acc> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name)
    }
}

impl<const MR: usize, const NR: usize, Acc: LADatum> MatMatMulKer for DynKernel<MR, NR, Acc> {
    type Acc = Acc;
    fn name(&self) -> &str {
        &self.name
    }

    fn mr(&self) -> usize {
        MR
    }

    fn nr(&self) -> usize {
        NR
    }

    fn arch(&self) -> Option<crate::isa::Arch> {
        self.arch
    }

    fn emulated(&self) -> bool {
        (self.emulated)()
    }

    fn built(&self) -> bool {
        self.built
    }

    fn isa(&self) -> crate::isa::IsaReq {
        self.isa
    }

    fn can_fuse(&self, spec: &FusedSpec) -> bool {
        (self.can_fuse)(spec)
    }

    fn kernel(&self, op: &[FusedKerSpec<Self::Acc>]) -> isize {
        unsafe { (self.kernel)(op) }
    }

    #[allow(clippy::type_complexity)]
    fn packings(&self) -> &[(Box<dyn MMMInputFormat>, Box<dyn MMMInputFormat>)] {
        &self.packings
    }

    fn stores(&self) -> Cow<'_, [DatumType]> {
        Cow::Borrowed(&self.stores)
    }

    fn boost(&self) -> isize {
        (self.boost)()
    }

    fn stores_row_major_tile(&self) -> bool {
        self.row_major_store
    }

    fn reads_live_columns(&self) -> bool {
        self.reads_live_columns
    }

    fn asks_for_next_panel(&self) -> bool {
        (self.asks_for_next_panel)()
    }

    fn stores_live_columns(&self) -> bool {
        self.stores_live_columns
    }

    fn stores_live_rows(&self) -> bool {
        self.stores_live_rows
    }

    fn thread_setup(&self) -> Option<ThreadSetup> {
        self.thread_setup
    }
}
