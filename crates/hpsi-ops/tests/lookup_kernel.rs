//! B2.1 — the CPU lookup kernel, verified against an independent reference.
//!
//! The reference decoder below is written from the contract in
//! `docs/audits/2026-11-18-hpsi-p04s-b2-architecture-feasibility.md` §5.2–§5.3,
//! not from the kernel: it walks the output column by column instead of group by
//! group, keeps one accumulator per element, and shares no code with
//! `VqMatrixView`. Every comparison is by `to_bits`, not by `==`, so a difference
//! in a single mantissa bit fails the test.
//!
//! Cases marked with a number follow the mission's mandatory list.

use hpsi_format::{MemorySource, ModelReader, ModelWriter, ReaderLimits};
use hpsi_ops::{HpsiVqExecutor, HpsiVqLayout, VqConfig, VqMatrix, VqMatrixView, lookup_hpsi_rows};
use std::io::Cursor;
use std::sync::Arc;

const GROUP: usize = 8;
const CENTROIDS: usize = 16;

// ---------------------------------------------------------------------------
// Independent reference implementation

/// Selector code for one group and stage, read straight from the contract:
/// global selector `group * codebook_count + stage`, low nibble first.
fn reference_code(selectors: &[u8], group: usize, codebook_count: usize, stage: usize) -> usize {
    let index = group * codebook_count + stage;
    let packed = selectors[index / 2];
    usize::from(if index % 2 == 0 {
        packed & 0x0f
    } else {
        packed >> 4
    })
}

/// Decode one row, column by column, stages accumulated in stage order.
///
/// Deliberately naive and structured differently from the kernel: this is the
/// second opinion, so it must not share the kernel's traversal.
fn reference_row(
    codebook: &[f32],
    codebook_count: usize,
    selectors: &[u8],
    cols: usize,
) -> Vec<f32> {
    let mut row = vec![0.0_f32; cols];
    for (column, slot) in row.iter_mut().enumerate() {
        let group = column / GROUP;
        let dimension = column % GROUP;
        let mut value = 0.0_f32;
        for stage in 0..codebook_count {
            let code = reference_code(selectors, group, codebook_count, stage);
            let offset = (stage * CENTROIDS + code) * GROUP + dimension;
            if stage == 0 {
                value = codebook[offset];
            } else {
                value += codebook[offset];
            }
        }
        *slot = value;
    }
    row
}

fn assert_same_bits(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length");
    for (index, (left, right)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{context}: value {index} is {left:?} but the reference says {right:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Handcrafted fixtures: exact binary values, so any mismatch is a logic error

/// Every `(stage, code, dimension)` triple gets a distinct exactly representable
/// value. A wrong nibble order, a wrong stage stride or a wrong group stride then
/// changes the result visibly instead of hiding inside rounding.
fn distinguishable_codebook(codebook_count: usize) -> Vec<f32> {
    (0..codebook_count * CENTROIDS * GROUP)
        .map(|index| (index as f32) * 0.25)
        .collect()
}

fn pack_selector(
    selectors: &mut [u8],
    group: usize,
    codebook_count: usize,
    stage: usize,
    code: u8,
) {
    let index = group * codebook_count + stage;
    let slot = &mut selectors[index / 2];
    if index % 2 == 0 {
        *slot = (*slot & 0xf0) | (code & 0x0f);
    } else {
        *slot = (*slot & 0x0f) | ((code & 0x0f) << 4);
    }
}

/// A selector stream for `rows` rows that exercises every code and every stage.
fn patterned_selectors(rows: usize, cols: usize, codebook_count: usize) -> Vec<u8> {
    let groups = cols / GROUP;
    let mut selectors = vec![0_u8; rows * groups * codebook_count / 2];
    for row in 0..rows {
        for group in 0..groups {
            for stage in 0..codebook_count {
                let code = ((row * 7 + group * 3 + stage * 5) % CENTROIDS) as u8;
                pack_selector(
                    &mut selectors,
                    row * groups + group,
                    codebook_count,
                    stage,
                    code,
                );
            }
        }
    }
    selectors
}

// ---------------------------------------------------------------------------
// Container-backed fixtures for the executor path

fn synthetic_weights(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|index| {
            let value = index as f32;
            (value * 0.017).sin() * 0.6 + (value * 0.0031).cos() * 0.2
        })
        .collect()
}

struct Container {
    reader: ModelReader,
    layout: HpsiVqLayout,
}

impl Container {
    fn new(rows: usize, cols: usize, codebook_count: usize, block_rows: usize) -> Self {
        let weights = synthetic_weights(rows, cols);
        let matrix = VqMatrix::encode(
            &weights,
            rows,
            cols,
            VqConfig {
                codebook_count,
                ..VqConfig::default()
            },
        )
        .unwrap();
        let tensors = matrix
            .to_hpsi_tensors(10, 11, block_rows * cols / GROUP * codebook_count / 2)
            .unwrap();
        let mut artifact = Cursor::new(Vec::new());
        ModelWriter::write(&mut artifact, &tensors).unwrap();
        let reader = ModelReader::open(
            Arc::new(MemorySource::new(artifact.into_inner())),
            &ReaderLimits::default(),
        )
        .unwrap();
        Self {
            reader,
            layout: HpsiVqLayout {
                codebook_tensor_id: 10,
                indices_tensor_id: 11,
                rows,
                cols,
                codebook_count,
            },
        }
    }

    /// Read the codebook and the whole selector stream straight from the container,
    /// without going through the executor, so the reference sees the same bytes the
    /// kernel sees but derives its own answer from them.
    fn reference_material(&self) -> (Vec<f32>, Vec<u8>) {
        let codebook_tensor = self.reader.tensor(self.layout.codebook_tensor_id).unwrap();
        let mut codebook_bytes = Vec::new();
        for block in 0..codebook_tensor.block_count {
            codebook_bytes.extend_from_slice(
                &self
                    .reader
                    .read_block(self.layout.codebook_tensor_id, block)
                    .unwrap()
                    .payload,
            );
        }
        let codebook = codebook_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        let indices_tensor = self.reader.tensor(self.layout.indices_tensor_id).unwrap();
        let mut selectors = Vec::new();
        for block in 0..indices_tensor.block_count {
            selectors.extend_from_slice(
                &self
                    .reader
                    .read_block(self.layout.indices_tensor_id, block)
                    .unwrap()
                    .payload,
            );
        }
        (codebook, selectors)
    }
}

// ---------------------------------------------------------------------------
// 1-3. Basic lookup, multiple ids, first and last id

#[test]
fn lookup_basic_row_matches_the_reference() {
    let rows = 6usize;
    let cols = 32usize;
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(rows, cols, 1);
    let view = VqMatrixView::new(rows, cols, 1, &codebook, &selectors).unwrap();

    let mut decoded = vec![0.0_f32; cols];
    view.decode_row(0, &mut decoded).unwrap();

    let expected = reference_row(&codebook, 1, &selectors[0..cols / GROUP / 2], cols);
    assert_same_bits(&decoded, &expected, "row 0");
    assert_eq!(decoded[0].to_bits(), (0.0_f32).to_bits());
}

#[test]
fn lookup_multiple_ids_preserves_order_and_repetition() {
    let rows = 8usize;
    let cols = 16usize;
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(rows, cols, 1);
    let view = VqMatrixView::new(rows, cols, 1, &codebook, &selectors).unwrap();
    let bytes_per_row = cols / GROUP / 2;

    let ids = [5_u32, 0, 5, 3];
    let mut decoded = vec![0.0_f32; ids.len() * cols];
    view.decode_rows(&ids, &mut decoded).unwrap();

    for (position, id) in ids.iter().enumerate() {
        let id = *id as usize;
        let expected = reference_row(
            &codebook,
            1,
            &selectors[id * bytes_per_row..(id + 1) * bytes_per_row],
            cols,
        );
        assert_same_bits(
            &decoded[position * cols..(position + 1) * cols],
            &expected,
            "batch",
        );
    }
    // A repeated id decodes to the same bits, not to a shared buffer.
    assert_same_bits(
        &decoded[0..cols],
        &decoded[2 * cols..3 * cols],
        "repeated id",
    );
}

#[test]
fn first_and_last_row_ids_are_valid() {
    let rows = 40usize;
    let cols = 16usize;
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(rows, cols, 1);
    let view = VqMatrixView::new(rows, cols, 1, &codebook, &selectors).unwrap();
    let bytes_per_row = cols / GROUP / 2;

    for id in [0usize, rows - 1] {
        let mut row = vec![0.0_f32; cols];
        view.decode_row(id, &mut row).unwrap();
        let expected = reference_row(
            &codebook,
            1,
            &selectors[id * bytes_per_row..(id + 1) * bytes_per_row],
            cols,
        );
        assert_same_bits(&row, &expected, "boundary row");
    }
}

// ---------------------------------------------------------------------------
// 4. Ids outside the range

#[test]
fn row_id_at_and_beyond_the_upper_bound_is_refused() {
    let rows = 4usize;
    let cols = 8usize;
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(rows, cols, 1);
    let view = VqMatrixView::new(rows, cols, 1, &codebook, &selectors).unwrap();

    let mut row = vec![0.0_f32; cols];
    assert!(view.decode_row(rows, &mut row).is_err());
    assert!(view.decode_row(rows + 1000, &mut row).is_err());

    let mut batch = vec![0.0_f32; cols];
    assert!(view.decode_rows(&[rows as u32], &mut batch).is_err());
    // u32::MAX is representable and must be refused, not wrapped into range.
    assert!(view.decode_rows(&[u32::MAX], &mut batch).is_err());
    // A batch with one valid and one invalid id writes nothing further and fails.
    let mut two = vec![0.0_f32; 2 * cols];
    assert!(view.decode_rows(&[1, rows as u32], &mut two).is_err());

    // Negative ids are not representable: the API takes u32, so the type system
    // excludes them. The boundary that *is* reachable is 0 and u32::MAX, tested
    // above; there is no signed entry point to exercise.
}

// ---------------------------------------------------------------------------
// 5. A single codebook, and a single centroid

#[test]
fn single_codebook_reproduces_its_centroid_exactly() {
    let cols = 16usize;
    let groups = cols / GROUP;
    // One stage; the codes pick three different centroids.
    let codebook = distinguishable_codebook(1);
    let mut selectors = vec![0_u8; groups / 2];
    pack_selector(&mut selectors, 0, 1, 0, 0);
    pack_selector(&mut selectors, 1, 1, 0, 15);

    let view = VqMatrixView::new(1, cols, 1, &codebook, &selectors).unwrap();
    let mut decoded = vec![0.0_f32; cols];
    view.decode_row(0, &mut decoded).unwrap();

    // Group 0 -> centroid 0, group 1 -> centroid 15, copied verbatim.
    assert_eq!(decoded[0..GROUP], codebook[0..GROUP]);
    assert_eq!(decoded[GROUP..2 * GROUP], codebook[15 * GROUP..16 * GROUP]);
    assert_same_bits(
        &decoded,
        &reference_row(&codebook, 1, &selectors, cols),
        "single codebook",
    );
}

#[test]
fn a_single_codebook_preserves_the_sign_of_negative_zero() {
    // A centroid of -0.0 must survive unchanged: the kernel assigns the first
    // stage instead of accumulating into a zero-initialised buffer.
    let mut codebook = vec![0.0_f32; CENTROIDS * GROUP];
    codebook[0] = -0.0;
    let selectors = vec![0_u8; 1]; // two groups, one codebook -> one packed byte
    let view = VqMatrixView::new(1, 2 * GROUP, 1, &codebook, &selectors).unwrap();
    let mut decoded = vec![0.0_f32; 2 * GROUP];
    view.decode_row(0, &mut decoded).unwrap();
    assert_eq!(decoded[0].to_bits(), (-0.0_f32).to_bits());
}

// ---------------------------------------------------------------------------
// 6-7. Minimal and empty dimensions

#[test]
fn minimum_row_addressable_dimensions_decode_two_groups() {
    // Two groups with one codebook is two selectors, i.e. one packed byte per row:
    // the narrowest shape whose rows start on a byte boundary.
    let codebook = distinguishable_codebook(1);
    let selectors = vec![0b0000_0000_u8]; // both groups -> code 0
    let view = VqMatrixView::new(1, 2 * GROUP, 1, &codebook, &selectors).unwrap();
    let mut decoded = vec![0.0_f32; 2 * GROUP];
    view.decode_row(0, &mut decoded).unwrap();
    let mut expected = codebook[0..GROUP].to_vec();
    expected.extend_from_slice(&codebook[0..GROUP]);
    assert_same_bits(&decoded, &expected, "minimum dimensions");
    assert_same_bits(
        &decoded,
        &reference_row(&codebook, 1, &selectors, 2 * GROUP),
        "minimum dimensions, reference",
    );
}

#[test]
fn a_row_without_a_byte_boundary_is_refused_not_misaddressed() {
    // One group and one codebook is a single selector per row, so rows share packed
    // bytes and no row starts on a boundary. The layout still admits the matrix for
    // whole-matrix matvec, but row-addressed decoding must refuse it instead of
    // slicing the stream at a wrong offset.
    let codebook = distinguishable_codebook(1);
    let selectors = vec![0x00_u8, 0x01]; // three single-selector rows, packed
    let view = VqMatrixView::new(3, GROUP, 1, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; GROUP];
    let error = view.decode_row(0, &mut row).unwrap_err();
    assert!(
        error.0.contains("not row aligned"),
        "expected the row-alignment refusal, got {error:?}"
    );
    // The whole-matrix path keeps working, which is why this is a precondition of
    // the lookup and not a defect of the layout.
    let mut whole = vec![0.0_f32; 3];
    view.matvec(&vec![1.0_f32; GROUP], &mut whole).unwrap();
}

#[test]
fn empty_batch_is_a_no_op_and_empty_dimensions_are_refused() {
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(4, 16, 1);
    let view = VqMatrixView::new(4, 16, 1, &codebook, &selectors).unwrap();

    // An empty batch is valid per the contract: it decodes nothing.
    let mut empty: [f32; 0] = [];
    view.decode_rows(&[], &mut empty).unwrap();

    // An empty *dimension* is not representable in the contract, at either layer.
    assert!(VqMatrixView::new(0, 16, 1, &codebook, &[]).is_err());
    assert!(VqMatrixView::new(4, 0, 1, &codebook, &[]).is_err());
}

// ---------------------------------------------------------------------------
// 8. Incompatible dimensions

#[test]
fn incompatible_shapes_are_refused() {
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(4, 16, 1);

    // Columns must be a positive multiple of the group size.
    for cols in [1usize, 7, 9, 12, 15] {
        assert!(
            VqMatrixView::new(1, cols, 1, &codebook, &selectors).is_err(),
            "cols {cols} must be refused"
        );
    }

    // Codebook count outside 1..=4.
    for count in [0usize, 5, 8] {
        assert!(
            VqMatrixView::new(1, 16, count, &codebook, &selectors).is_err(),
            "codebook_count {count} must be refused"
        );
    }

    // Selector stream that does not describe exactly the declared shape.
    let view = VqMatrixView::new(4, 16, 1, &codebook, &selectors).unwrap();
    let mut short_out = vec![0.0_f32; 16 - 1];
    assert!(view.decode_row(0, &mut short_out).is_err());
    let mut long_out = vec![0.0_f32; 16 + 1];
    assert!(view.decode_row(0, &mut long_out).is_err());

    // Output buffer that does not match the batch.
    let mut wrong_batch = vec![0.0_f32; 16];
    assert!(view.decode_rows(&[0, 1], &mut wrong_batch).is_err());

    // Codebook with the wrong number of values for the declared count.
    assert!(VqMatrixView::new(1, 16, 1, &codebook[..codebook.len() - 1], &selectors).is_err());
    let mut extra = codebook.clone();
    extra.push(1.0);
    assert!(VqMatrixView::new(1, 16, 1, &extra, &selectors).is_err());
}

// ---------------------------------------------------------------------------
// 9. Overflow

#[test]
fn overflow_in_derived_sizes_is_refused() {
    // A layout whose row count cannot be multiplied by the row width without
    // wrapping is refused before any allocation or read.
    let layout = HpsiVqLayout {
        codebook_tensor_id: 10,
        indices_tensor_id: 11,
        rows: usize::MAX,
        cols: 512,
        codebook_count: 1,
    };
    let container = Container::new(8, 16, 1, 4);
    let error = match HpsiVqExecutor::new(&container.reader, layout) {
        Ok(_) => panic!("an overflowing layout must be refused"),
        Err(error) => error,
    };
    assert!(
        error.0.contains("overflow"),
        "expected an overflow error, got {error:?}"
    );

    // The batch path guards `rows.len() * cols` before touching anything.
    let container = Container::new(8, 16, 1, 4);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let mut one = vec![0.0_f32; 16];
    assert!(executor.lookup_rows(&[0], &mut one).is_ok());
    // Declaring more rows than the output can hold is refused rather than sized.
    assert!(executor.lookup_rows(&[0, 1], &mut one).is_err());
}

// ---------------------------------------------------------------------------
// 10. Truncation

#[test]
fn truncated_streams_are_refused() {
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(4, 16, 1);

    // One byte short of the required selector stream.
    assert!(VqMatrixView::new(4, 16, 1, &codebook, &selectors[..selectors.len() - 1]).is_err());
    // One byte long.
    let mut long = selectors.clone();
    long.push(0);
    assert!(VqMatrixView::new(4, 16, 1, &codebook, &long).is_err());
    // Empty selector stream against a non-empty shape.
    assert!(VqMatrixView::new(4, 16, 1, &codebook, &[]).is_err());
    // Empty codebook against a non-empty shape.
    assert!(VqMatrixView::new(4, 16, 1, &[], &selectors).is_err());
}

#[test]
fn a_container_whose_index_tensor_is_missing_is_refused_before_decoding() {
    let container = Container::new(8, 16, 1, 4);
    let layout = HpsiVqLayout {
        codebook_tensor_id: 10,
        indices_tensor_id: 99, // no such tensor
        ..container.layout
    };
    assert!(HpsiVqExecutor::new(&container.reader, layout).is_err());
    // The free function takes the same path.
    let mut output = vec![0.0_f32; 16];
    assert!(
        lookup_hpsi_rows(&container.reader, layout, &[0], &mut output).is_err(),
        "a layout naming an absent tensor cannot produce a row"
    );
}

// ---------------------------------------------------------------------------
// 11. Determinism

#[test]
fn lookup_is_deterministic_across_calls_and_request_orders() {
    let container = Container::new(64, 32, 2, 16);
    let ids = [63_u32, 0, 31, 63, 7];

    let mut first = vec![0.0_f32; ids.len() * 32];
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    executor.lookup_rows(&ids, &mut first).unwrap();

    for _ in 0..3 {
        let mut again = vec![0.0_f32; ids.len() * 32];
        executor.lookup_rows(&ids, &mut again).unwrap();
        assert_same_bits(&again, &first, "repeated call");
    }

    // Reversing the request order must reverse the output blocks and change nothing
    // else: the block visit order is derived from the ids, not from request order.
    let reversed: Vec<u32> = ids.iter().rev().copied().collect();
    let mut reversed_output = vec![0.0_f32; ids.len() * 32];
    executor
        .lookup_rows(&reversed, &mut reversed_output)
        .unwrap();
    let mut expected: Vec<f32> = Vec::with_capacity(first.len());
    for id in &reversed {
        let position = ids.iter().position(|candidate| candidate == id).unwrap();
        expected.extend_from_slice(&first[position * 32..(position + 1) * 32]);
    }
    assert_same_bits(&reversed_output, &expected, "reversed request order");
}

#[test]
fn lookup_reads_each_touched_index_block_exactly_once() {
    let rows = 64usize;
    let cols = 16usize;
    let block_rows = 8usize;
    let container = Container::new(rows, cols, 1, block_rows);
    let bytes_per_row = cols / GROUP / 2;
    let block_bytes = (block_rows * bytes_per_row) as u64;

    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    assert_eq!(
        container.reader.block(11, 0).unwrap().payload_length,
        block_bytes,
        "fixture assumption: each index block holds one row group"
    );

    let mut output = vec![0.0_f32; 4 * cols];
    let ops_before = container.reader.stats().read_operations;
    let payload_before = container.reader.stats().payload_bytes_read;

    // Four ids, all inside the second block, requested in scattered order.
    executor.lookup_rows(&[11, 9, 15, 10], &mut output).unwrap();
    assert_eq!(
        container.reader.stats().read_operations - ops_before,
        1,
        "one block, one read"
    );
    assert_eq!(
        container.reader.stats().payload_bytes_read - payload_before,
        block_bytes,
        "one block, one block of bytes"
    );

    // Sixteen ids over all eight blocks, each block asked for twice: still one read
    // per block, and no neighbouring block is touched.
    let ops_before = container.reader.stats().read_operations;
    let payload_before = container.reader.stats().payload_bytes_read;
    let mut wide = vec![0.0_f32; 16 * cols];
    let ids: Vec<u32> = (0..8u32).map(|value| value * 8).chain(0..8u32).collect();
    executor.lookup_rows(&ids, &mut wide).unwrap();
    assert_eq!(
        container.reader.stats().read_operations - ops_before,
        8,
        "eight blocks, eight reads"
    );
    assert_eq!(
        container.reader.stats().payload_bytes_read - payload_before,
        8 * block_bytes,
        "no block is read twice and no neighbouring block is touched"
    );
}

// ---------------------------------------------------------------------------
// 12. Byte-for-byte equivalence with the independent reference

#[test]
fn container_lookup_matches_the_reference_bit_for_bit() {
    for (rows, cols, codebook_count, block_rows) in [
        (64usize, 16usize, 1usize, 8usize),
        (32, 512, 1, 8),
        (48, 64, 2, 12),
        (24, 32, 4, 6),
    ] {
        let container = Container::new(rows, cols, codebook_count, block_rows);
        let (codebook, selectors) = container.reference_material();
        let bytes_per_row = cols / GROUP * codebook_count / 2;

        // Every row once, plus repeats, in an order that is not sorted.
        let mut ids: Vec<u32> = (0..rows as u32).collect();
        ids.reverse();
        ids.extend([0, rows as u32 - 1, rows as u32 / 2]);

        let mut decoded = vec![0.0_f32; ids.len() * cols];
        let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
        executor.lookup_rows(&ids, &mut decoded).unwrap();

        for (position, id) in ids.iter().enumerate() {
            let id = *id as usize;
            let expected = reference_row(
                &codebook,
                codebook_count,
                &selectors[id * bytes_per_row..(id + 1) * bytes_per_row],
                cols,
            );
            assert_same_bits(
                &decoded[position * cols..(position + 1) * cols],
                &expected,
                &format!("rows={rows} cols={cols} codebooks={codebook_count} id={id}"),
            );
        }
    }
}

#[test]
fn additive_codebooks_match_the_reference_bit_for_bit() {
    // Two and four stages exercise the additive sum, where a wrong stage order
    // changes the bits.
    for codebook_count in [2usize, 3, 4] {
        let rows = 16usize;
        let cols = 48usize; // 6 groups, so every count 1..=4 stays row aligned
        let codebook = distinguishable_codebook(codebook_count);
        let selectors = patterned_selectors(rows, cols, codebook_count);
        let view = VqMatrixView::new(rows, cols, codebook_count, &codebook, &selectors).unwrap();
        let bytes_per_row = cols / GROUP * codebook_count / 2;

        let ids: Vec<u32> = (0..rows as u32).rev().collect();
        let mut decoded = vec![0.0_f32; ids.len() * cols];
        view.decode_rows(&ids, &mut decoded).unwrap();
        for (position, id) in ids.iter().enumerate() {
            let id = *id as usize;
            let expected = reference_row(
                &codebook,
                codebook_count,
                &selectors[id * bytes_per_row..(id + 1) * bytes_per_row],
                cols,
            );
            assert_same_bits(
                &decoded[position * cols..(position + 1) * cols],
                &expected,
                &format!("codebooks={codebook_count}"),
            );
        }
    }
}

#[test]
fn rounding_heavy_weights_also_match_the_reference() {
    // Same order of operations, awkward values: the reference must still agree bit
    // for bit, which it only can if both sum stages in the same order.
    let rows = 32usize;
    let cols = 96usize;
    let weights = synthetic_weights(rows, cols);
    let matrix = VqMatrix::encode(
        &weights[..rows * cols],
        rows,
        cols,
        VqConfig {
            codebook_count: 3,
            ..VqConfig::default()
        },
    )
    .unwrap();
    let view = matrix.view();
    let bytes_per_row = cols / GROUP * 3 / 2;

    let ids: Vec<u32> = (0..rows as u32).collect();
    let mut decoded = vec![0.0_f32; ids.len() * cols];
    view.decode_rows(&ids, &mut decoded).unwrap();
    for (position, id) in ids.iter().enumerate() {
        let id = *id as usize;
        let expected = reference_row(
            matrix.codebook(),
            3,
            &matrix.packed_indices()[id * bytes_per_row..(id + 1) * bytes_per_row],
            cols,
        );
        assert_same_bits(
            &decoded[position * cols..(position + 1) * cols],
            &expected,
            "rounding-heavy",
        );
    }
}

// ---------------------------------------------------------------------------
// Cross-check against the existing matvec, and panic-freedom on malformed input

#[test]
fn lookup_agrees_with_a_one_hot_matvec_except_for_the_sign_of_zero() {
    // A one-hot input at column `c` makes the existing matvec emit column `c` of
    // every row. That is the same number the lookup decodes, computed by a different
    // traversal: matvec walks all groups and accumulates dot products, the lookup
    // walks the row's own groups. They can differ only in the sign of a zero, because
    // adding the exact zeros of the other groups turns -0.0 into +0.0.
    let rows = 16usize;
    let cols = 32usize;
    let codebook = distinguishable_codebook(1);
    let selectors = patterned_selectors(rows, cols, 1);
    let view = VqMatrixView::new(rows, cols, 1, &codebook, &selectors).unwrap();
    let bytes_per_row = cols / GROUP / 2;

    let mut compared = 0usize;
    for row in [0usize, 5, rows - 1] {
        let mut decoded = vec![0.0_f32; cols];
        view.decode_row(row, &mut decoded).unwrap();
        let reference = reference_row(
            &codebook,
            1,
            &selectors[row * bytes_per_row..(row + 1) * bytes_per_row],
            cols,
        );
        assert_same_bits(&decoded, &reference, "lookup row");

        for column in [0usize, 7, cols - 1] {
            let mut one_hot = vec![0.0_f32; cols];
            one_hot[column] = 1.0;
            let mut whole = vec![0.0_f32; rows];
            view.matvec(&one_hot, &mut whole).unwrap();
            let via_matvec = whole[row];
            if decoded[column] == 0.0 && via_matvec == 0.0 {
                // Only the sign of zero may differ between the two traversals.
                continue;
            }
            assert_eq!(
                via_matvec.to_bits(),
                decoded[column].to_bits(),
                "row {row} column {column}: matvec {via_matvec:?} vs lookup {:?}",
                decoded[column]
            );
            compared += 1;
        }
    }
    assert!(compared >= 6, "the comparison must actually compare values");
}

#[test]
fn malformed_selector_streams_never_panic() {
    let codebook = distinguishable_codebook(2);
    let cols = 24usize;
    let bytes_per_row = cols / GROUP * 2 / 2;

    // Every single-byte corruption of a syntactically valid stream either decodes
    // or is refused, and neither path may panic: the selector nibble is in 0..16
    // by construction, so the contract makes all of these decodable, which is why
    // the *length* is the only structural invariant a kernel can enforce here.
    for byte in 0..=255u8 {
        let mut selectors = vec![0_u8; bytes_per_row];
        selectors[0] = byte;
        let Ok(view) = VqMatrixView::new(1, cols, 2, &codebook, &selectors) else {
            panic!("a single-byte stream of the right length must build a view");
        };
        let mut row = vec![0.0_f32; cols];
        view.decode_row(0, &mut row).unwrap();
        assert!(row.iter().all(|value| value.is_finite()));
    }

    // Non-finite codebooks are refused at construction, never decoded.
    let mut broken = codebook.clone();
    broken[0] = f32::NAN;
    assert!(VqMatrixView::new(1, cols, 2, &broken, &vec![0_u8; bytes_per_row]).is_err());
    let mut infinite = codebook.clone();
    infinite[1] = f32::INFINITY;
    assert!(VqMatrixView::new(1, cols, 2, &infinite, &vec![0_u8; bytes_per_row]).is_err());

    // Output buffers of every wrong length are refused rather than written past.
    for length in [0usize, 1, cols - 1, cols + 1, 1024] {
        let selectors = vec![0_u8; bytes_per_row];
        let view = VqMatrixView::new(1, cols, 2, &codebook, &selectors).unwrap();
        let mut row = vec![0.0_f32; length];
        assert!(
            view.decode_row(0, &mut row).is_err(),
            "length {length} must be refused"
        );
    }
}

#[test]
fn a_batch_above_the_kernel_row_limit_is_refused_without_allocating_output() {
    let container = Container::new(8, 16, 1, 4);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let ids = vec![0_u32; (1 << 20) + 1];
    // The output buffer is deliberately tiny: the limit check must fire before any
    // size is derived from it, so the mismatch is reported, not allocated.
    let mut output = vec![0.0_f32; 8];
    assert!(executor.lookup_rows(&ids, &mut output).is_err());
}
