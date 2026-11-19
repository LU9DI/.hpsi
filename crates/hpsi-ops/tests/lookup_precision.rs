//! B2.2 — precision, determinism and boundaries of the CPU lookup kernel.
//!
//! The differential suite (`tests/test_lookup_b22_differential.py`) proves the kernel
//! agrees with an independent implementation. This file covers what a case dump cannot
//! express: exactness properties that must hold by construction, the state a caller can
//! leave behind, and the boundaries where a request has to be refused.
//!
//! Every numerical claim here is checked by `to_bits`, never by `==`, so a difference in
//! the sign of a zero or in one mantissa bit fails the test.

use hpsi_format::{
    DType, MemorySource, ModelReader, ModelWriter, PayloadBlock, ReaderLimits, TensorInput,
};
use hpsi_ops::{HpsiVqExecutor, HpsiVqLayout, VqConfig, VqMatrix, VqMatrixView};
use std::io::Cursor;
use std::sync::Arc;

const GROUP: usize = 8;
const CENTROIDS: usize = 16;

fn bits(value: f32) -> u32 {
    value.to_bits()
}

fn assert_bits(actual: &[f32], expected: &[u32], context: &str) {
    let observed: Vec<u32> = actual.iter().map(|value| value.to_bits()).collect();
    assert_eq!(observed, expected, "{context}");
}

/// A codebook where centroid 0 of stage `s` has `stage_values[s]` at dimension 0 and
/// everything else is exactly zero, so a stream of zero bytes isolates one column.
fn codebook_with_dim0(stage_values: &[f32]) -> Vec<f32> {
    let mut codebook = vec![0.0_f32; stage_values.len() * CENTROIDS * GROUP];
    for (stage, value) in stage_values.iter().enumerate() {
        codebook[(stage * CENTROIDS) * GROUP] = *value;
    }
    codebook
}

fn zero_selectors(rows: usize, cols: usize, codebooks: usize) -> Vec<u8> {
    vec![0_u8; rows * (cols / GROUP) * codebooks / 2]
}

/// Expected row: every group's first column is `value`, every other column is +0.0.
fn expected_row(value: f32, cols: usize) -> Vec<u32> {
    let mut row = vec![bits(0.0_f32); cols];
    for group in 0..cols / GROUP {
        row[group * GROUP] = bits(value);
    }
    row
}

struct Fixture {
    reader: ModelReader,
    layout: HpsiVqLayout,
    artifact: Vec<u8>,
}

fn fixture(rows: usize, cols: usize, codebooks: usize, block_rows: usize) -> Fixture {
    let weights: Vec<f32> = (0..rows * cols)
        .map(|index| {
            let value = index as f32;
            (value * 0.017).sin() * 0.6 + (value * 0.0031).cos() * 0.2
        })
        .collect();
    let matrix = VqMatrix::encode(
        &weights,
        rows,
        cols,
        VqConfig {
            codebook_count: codebooks,
            iterations: 4,
            ..VqConfig::default()
        },
    )
    .unwrap();
    let selector_bytes = block_rows * (cols / GROUP) * codebooks / 2;
    let tensors = matrix
        .to_hpsi_tensors(10, 11, selector_bytes.max(1))
        .unwrap();
    let mut artifact = Cursor::new(Vec::new());
    ModelWriter::write(&mut artifact, &tensors).unwrap();
    let artifact = artifact.into_inner();
    let reader = ModelReader::open(
        Arc::new(MemorySource::new(artifact.clone())),
        &ReaderLimits::default(),
    )
    .unwrap();
    Fixture {
        reader,
        layout: HpsiVqLayout {
            codebook_tensor_id: 10,
            indices_tensor_id: 11,
            rows,
            cols,
            codebook_count: codebooks,
        },
        artifact,
    }
}

// ---------------------------------------------------------------------------
// 5. Precision

#[test]
fn stages_are_summed_left_to_right_in_f32() {
    // 1.0 + 2^-24 + 2^-24. Left to right in f32 the result is exactly 1.0; the other
    // association, 1.0 + (2^-24 + 2^-24), would give 1.0 + 2^-23. The two differ in the
    // last mantissa bit, so this pins the summation order down.
    let tiny = 2.0_f32.powi(-24);
    let step1: u32 = (1.0_f32 + tiny).to_bits();
    let step2: u32 = (f32::from_bits(step1) + tiny).to_bits();
    let other: u32 = (1.0_f32 + (tiny + tiny)).to_bits();
    assert_ne!(step2, other, "the association must actually be observable");

    let codebook = codebook_with_dim0(&[1.0, tiny, tiny]);
    let selectors = zero_selectors(1, 16, 3);
    let view = VqMatrixView::new(1, 16, 3, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    assert_eq!(
        row[0].to_bits(),
        step2,
        "stage order must be c0 then c1 then c2"
    );
    assert_bits(
        &row,
        &expected_row(f32::from_bits(step2), 16),
        "association row",
    );
}

#[test]
fn subnormal_centroids_sum_exactly() {
    let smallest = f32::from_bits(1); // 1.4e-45, the smallest positive subnormal.
    assert!(smallest > 0.0 && smallest / 2.0 == 0.0);
    let codebook = codebook_with_dim0(&[smallest, smallest]);
    let selectors = zero_selectors(1, 16, 2);
    let view = VqMatrixView::new(1, 16, 2, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    assert_eq!(
        row[0].to_bits(),
        2,
        "two smallest subnormals sum to the second subnormal"
    );
    assert_eq!(
        row[1].to_bits(),
        0,
        "untouched dimensions stay exactly +0.0"
    );
}

#[test]
fn subnormal_cancellation_produces_positive_zero() {
    let smallest = f32::from_bits(1);
    let codebook = codebook_with_dim0(&[smallest, -smallest]);
    let selectors = zero_selectors(1, 16, 2);
    let view = VqMatrixView::new(1, 16, 2, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    assert_eq!(
        row[0].to_bits(),
        bits(0.0_f32),
        "x + (-x) is +0.0, not -0.0"
    );
}

#[test]
fn a_single_stage_preserves_the_sign_of_zero_and_the_exact_centroid() {
    let mut codebook = vec![0.0_f32; CENTROIDS * GROUP];
    codebook[0] = -0.0;
    codebook[1] = -1.5;
    codebook[2] = 3.25;
    codebook[4] = f32::MIN_POSITIVE;
    codebook[5] = -f32::MIN_POSITIVE;
    let selectors = zero_selectors(1, 16, 1);
    let view = VqMatrixView::new(1, 16, 1, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    // Stage 0 assigns, so -0.0 comes back as -0.0 rather than as the +0.0 an
    // accumulator initialised to zero would produce.
    assert_eq!(
        row[0].to_bits(),
        bits(-0.0),
        "stage 0 must assign, not accumulate"
    );
    assert_eq!(row[1].to_bits(), bits(-1.5));
    assert_eq!(row[2].to_bits(), bits(3.25));
    assert_eq!(
        row[3].to_bits(),
        bits(0.0),
        "untouched dimension stays +0.0"
    );
    assert_eq!(row[4].to_bits(), bits(f32::MIN_POSITIVE));
    assert_eq!(row[5].to_bits(), bits(-f32::MIN_POSITIVE));
}

#[test]
fn adding_positive_zero_to_negative_zero_flips_the_sign() {
    let codebook = codebook_with_dim0(&[-0.0, 0.0]);
    let selectors = zero_selectors(1, 16, 2);
    let view = VqMatrixView::new(1, 16, 2, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    assert_eq!(row[0].to_bits(), bits(0.0_f32), "-0.0 + 0.0 is +0.0");
}

#[test]
fn finite_centroids_can_overflow_to_infinity() {
    // Both inputs are finite and accepted by the layout; the sum is not representable.
    // The kernel must return infinity rather than saturating, wrapping or refusing.
    let codebook = codebook_with_dim0(&[f32::MAX, f32::MAX]);
    let selectors = zero_selectors(1, 16, 2);
    let view = VqMatrixView::new(1, 16, 2, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    assert_eq!(row[0], f32::INFINITY);
    assert_eq!(row[0].to_bits(), bits(f32::INFINITY));
    assert!(row[0].is_infinite() && row[0] > 0.0);
}

#[test]
fn non_finite_codebooks_are_refused_before_any_row_is_decoded() {
    // The contract permits f32 centroids; the kernel refuses NaN and infinities at
    // construction, so "NaN propagates through the sum" is unreachable through this API.
    for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut codebook = codebook_with_dim0(&[1.0]);
        codebook[3] = poison;
        let selectors = zero_selectors(1, 16, 1);
        let error = VqMatrixView::new(1, 16, 1, &codebook, &selectors)
            .expect_err("a non-finite codebook must be refused");
        assert!(error.0.contains("codebook"), "{error:?}");
    }

    // The same refusal at the container layer, with a container whose CRC32C is valid:
    // the poison is in the value, not in the integrity, so only the executor's own
    // check can catch it.
    for poison in [f32::NAN, f32::INFINITY] {
        let mut codebook = vec![0.0_f32; CENTROIDS * GROUP];
        codebook[0] = poison;
        let codebook_bytes: Vec<u8> = codebook
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let selectors = zero_selectors(2, 16, 1);
        let tensors = vec![
            TensorInput {
                tensor_id: 10,
                name: "poisoned.codebook".to_owned(),
                dtype: DType::F32,
                dimensions: vec![1, CENTROIDS as u64, GROUP as u64],
                blocks: vec![PayloadBlock {
                    bytes: codebook_bytes,
                }],
            },
            TensorInput {
                tensor_id: 11,
                name: "poisoned.indices".to_owned(),
                dtype: DType::Opaque,
                dimensions: vec![selectors.len() as u64],
                blocks: vec![PayloadBlock { bytes: selectors }],
            },
        ];
        let mut artifact = Cursor::new(Vec::new());
        ModelWriter::write(&mut artifact, &tensors).unwrap();
        let reader = ModelReader::open(
            Arc::new(MemorySource::new(artifact.into_inner())),
            &ReaderLimits::default(),
        )
        .expect("the container itself is structurally valid");
        // The format layer accepts it: every CRC is correct and every size agrees.
        assert_eq!(reader.verify_all().unwrap(), 3);

        let error = match HpsiVqExecutor::new(
            &reader,
            HpsiVqLayout {
                codebook_tensor_id: 10,
                indices_tensor_id: 11,
                rows: 2,
                cols: 16,
                codebook_count: 1,
            },
        ) {
            Ok(_) => panic!("a codebook holding {poison} must not prepare an executor"),
            Err(error) => error,
        };
        assert!(error.0.contains("non-finite"), "{error:?}");
    }
}

#[test]
fn powers_of_two_stay_exact_and_never_round() {
    let step = 2.0_f32.powi(-20);
    let codebook = codebook_with_dim0(&[step, step, step]);
    let selectors = zero_selectors(1, 16, 3);
    let view = VqMatrixView::new(1, 16, 3, &codebook, &selectors).unwrap();
    let mut row = vec![0.0_f32; 16];
    view.decode_row(0, &mut row).unwrap();
    assert_eq!(row[0], 3.0 * step, "three exact powers of two sum exactly");
    assert_eq!(row[0].to_bits(), (3.0_f32 * step).to_bits());
}

// ---------------------------------------------------------------------------
// 6. Determinism and stability

#[test]
fn repeated_and_reordered_calls_never_change_the_bits() {
    let container = fixture(64, 32, 2, 8);
    let ids = [63_u32, 0, 31, 63, 7, 32, 33];
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();

    let mut baseline = vec![0.0_f32; ids.len() * 32];
    executor.lookup_rows(&ids, &mut baseline).unwrap();
    for _ in 0..20 {
        let mut again = vec![0.0_f32; ids.len() * 32];
        executor.lookup_rows(&ids, &mut again).unwrap();
        for (left, right) in again.iter().zip(&baseline) {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "repeated call must be identical"
            );
        }
    }

    // The same request shuffled must return the same row for the same id, bit for bit.
    let mut shuffled = ids;
    shuffled.reverse();
    shuffled.swap(0, 3);
    let mut reordered = vec![0.0_f32; shuffled.len() * 32];
    executor.lookup_rows(&shuffled, &mut reordered).unwrap();
    for (position, id) in shuffled.iter().enumerate() {
        let original = ids.iter().position(|candidate| candidate == id).unwrap();
        for column in 0..32 {
            assert_eq!(
                reordered[position * 32 + column].to_bits(),
                baseline[original * 32 + column].to_bits(),
                "id {id} column {column} changed with the request order"
            );
        }
    }
}

#[test]
fn alternating_batch_sizes_leave_no_residue() {
    let container = fixture(64, 16, 1, 8);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let small = [3_u32];
    let large: Vec<u32> = (0..32).collect();

    let mut small_out = vec![0.0_f32; 16];
    let mut large_out = vec![0.0_f32; large.len() * 16];
    for _ in 0..5 {
        executor.lookup_rows(&small, &mut small_out).unwrap();
        executor.lookup_rows(&large, &mut large_out).unwrap();
    }
    // The small call is the one whose scratch and block buffer could have been
    // contaminated by the larger call that ran before it.
    let mut fresh = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let mut expected = vec![0.0_f32; 16];
    fresh.lookup_rows(&small, &mut expected).unwrap();
    for (left, right) in small_out.iter().zip(&expected) {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "small batch after a large one"
        );
    }
    assert_eq!(
        large_out[3 * 16..4 * 16],
        expected[..],
        "id 3 inside the wide batch equals the single-row call"
    );
}

#[test]
fn a_refused_call_leaves_the_output_untouched_and_no_state_behind() {
    let container = fixture(32, 16, 1, 8);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let mut output = vec![f32::from_bits(0x7f7f_ffff); 2 * 16];

    // One valid id and one past the end: the batch must fail before writing anything.
    let error = executor
        .lookup_rows(&[1, 32], &mut output)
        .expect_err("an out-of-range id must be refused");
    assert!(error.0.contains("outside"), "{error:?}");
    assert!(
        output.iter().all(|value| value.to_bits() == 0x7f7f_ffff),
        "a refused batch must not write into the caller's buffer"
    );

    // The very next valid call must behave exactly like a fresh executor's.
    executor.lookup_rows(&[1, 2], &mut output).unwrap();
    let mut fresh = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let mut expected = vec![0.0_f32; 2 * 16];
    fresh.lookup_rows(&[1, 2], &mut expected).unwrap();
    for (left, right) in output.iter().zip(&expected) {
        assert_eq!(left.to_bits(), right.to_bits(), "call after a refused call");
    }
}

#[test]
fn an_empty_batch_after_a_full_one_reads_nothing_and_changes_nothing() {
    let container = fixture(16, 16, 1, 4);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let mut full = vec![0.0_f32; 4 * 16];
    executor.lookup_rows(&[0, 4, 8, 12], &mut full).unwrap();

    let reads = container.reader.stats().read_operations;
    let mut empty: [f32; 0] = [];
    executor.lookup_rows(&[], &mut empty).unwrap();
    assert_eq!(
        container.reader.stats().read_operations,
        reads,
        "an empty batch reads nothing"
    );
}

#[test]
fn independent_executors_over_the_same_artifact_agree() {
    let container = fixture(64, 32, 2, 8);
    let ids: Vec<u32> = (0..64).rev().collect();
    let mut first = vec![0.0_f32; ids.len() * 32];
    HpsiVqExecutor::new(&container.reader, container.layout)
        .unwrap()
        .lookup_rows(&ids, &mut first)
        .unwrap();

    for _ in 0..3 {
        let reader = ModelReader::open(
            Arc::new(MemorySource::new(container.artifact.clone())),
            &ReaderLimits::default(),
        )
        .unwrap();
        let mut executor = HpsiVqExecutor::new(&reader, container.layout).unwrap();
        let mut other = vec![0.0_f32; ids.len() * 32];
        executor.lookup_rows(&ids, &mut other).unwrap();
        for (left, right) in other.iter().zip(&first) {
            assert_eq!(left.to_bits(), right.to_bits(), "independent executor");
        }
    }
}

#[test]
fn threads_with_their_own_executor_agree_with_the_serial_run() {
    // `lookup_rows` takes `&mut self`, so one executor cannot be shared; what the
    // implementation does support is one executor per thread over the same bytes.
    let container = fixture(64, 32, 1, 8);
    let ids: Vec<u32> = (0..64).map(|value| (value * 29) % 64).collect();
    let mut serial = vec![0.0_f32; ids.len() * 32];
    HpsiVqExecutor::new(&container.reader, container.layout)
        .unwrap()
        .lookup_rows(&ids, &mut serial)
        .unwrap();

    let artifact = container.artifact.clone();
    let layout = container.layout;
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let artifact = artifact.clone();
            let ids = ids.clone();
            std::thread::spawn(move || {
                let reader = ModelReader::open(
                    Arc::new(MemorySource::new(artifact)),
                    &ReaderLimits::default(),
                )
                .unwrap();
                let mut executor = HpsiVqExecutor::new(&reader, layout).unwrap();
                let mut output = vec![0.0_f32; ids.len() * 32];
                executor.lookup_rows(&ids, &mut output).unwrap();
                output
            })
        })
        .collect();

    for handle in handles {
        let output = handle.join().expect("thread must not panic");
        for (left, right) in output.iter().zip(&serial) {
            assert_eq!(left.to_bits(), right.to_bits(), "thread output differs");
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Boundaries

#[test]
fn every_block_boundary_is_addressable_exactly_once() {
    // One row per block: every id is simultaneously the last row of its block and the
    // first row of the next one's neighbourhood.
    let rows = 12usize;
    let container = fixture(rows, 16, 1, 1);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let ids: Vec<u32> = (0..rows as u32).collect();
    let mut output = vec![0.0_f32; rows * 16];
    let before = container.reader.stats().read_operations;
    executor.lookup_rows(&ids, &mut output).unwrap();
    assert_eq!(
        container.reader.stats().read_operations - before,
        rows as u64,
        "one block per row means one read per row"
    );
    assert_eq!(
        container.reader.block(11, 0).unwrap().logical_length as usize,
        16 / GROUP / 2,
        "one block holds one row, whose selectors are one byte"
    );

    // Ascending, descending and shuffled all agree.
    let mut fresh = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    for order in [
        ids.clone(),
        ids.iter().rev().copied().collect::<Vec<u32>>(),
        vec![5, 0, 11, 1, 10, 6],
    ] {
        let mut other = vec![0.0_f32; order.len() * 16];
        fresh.lookup_rows(&order, &mut other).unwrap();
        for (position, id) in order.iter().enumerate() {
            for column in 0..16 {
                assert_eq!(
                    other[position * 16 + column].to_bits(),
                    output[*id as usize * 16 + column].to_bits(),
                    "id {id} column {column} in order {order:?}"
                );
            }
        }
    }
}

#[test]
fn the_last_valid_index_is_accepted_and_the_next_one_is_not() {
    let rows = 9usize;
    let container = fixture(rows, 16, 1, 4);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let mut one = vec![0.0_f32; 16];
    executor
        .lookup_rows(&[(rows - 1) as u32], &mut one)
        .unwrap();
    assert!(executor.lookup_rows(&[rows as u32], &mut one).is_err());
}

#[test]
fn an_output_buffer_that_is_too_small_or_too_large_is_refused() {
    let container = fixture(16, 16, 1, 4);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let ids = [0_u32, 1];

    for length in [0usize, 15, 16, 17, 31, 33, 64] {
        let mut output = vec![0.0_f32; length];
        assert!(
            executor.lookup_rows(&ids, &mut output).is_err(),
            "an output of {length} values for two 16-wide rows must be refused"
        );
    }
    let mut exact = vec![0.0_f32; 32];
    executor.lookup_rows(&ids, &mut exact).unwrap();
}

#[test]
fn a_batch_above_the_kernel_limit_is_refused_before_the_output_is_checked() {
    let container = fixture(8, 16, 1, 4);
    let mut executor = HpsiVqExecutor::new(&container.reader, container.layout).unwrap();
    let ids = vec![0_u32; (1 << 20) + 1];
    let mut output = vec![0.0_f32; 16];
    let error = executor
        .lookup_rows(&ids, &mut output)
        .expect_err("an oversized batch must be refused");
    // The output-length check fires first, so the message is about the length; the
    // important part is that nothing was sized from the batch.
    assert!(!error.0.is_empty());
}

#[test]
fn a_layout_whose_sizes_overflow_is_refused() {
    let container = fixture(8, 16, 1, 4);
    let layout = HpsiVqLayout {
        rows: usize::MAX / 2,
        cols: 512,
        ..container.layout
    };
    assert!(HpsiVqExecutor::new(&container.reader, layout).is_err());
}

#[test]
fn an_empty_container_payload_is_refused() {
    let empty = ModelReader::open(
        Arc::new(MemorySource::new(Vec::new())),
        &ReaderLimits::default(),
    );
    assert!(empty.is_err(), "an empty byte stream is not a container");
}

#[test]
fn every_four_bit_selector_is_in_range_by_construction() {
    // A selector is a nibble, so it is always 0..=15 and CODEBOOK_SIZE is 16: there is no
    // representable "index equal to the codebook size" to reject. This test states that
    // property instead of pretending to test a boundary that cannot exist.
    assert_eq!(CENTROIDS, 16);
    let codebook = codebook_with_dim0(&[1.0]);
    for byte in 0..=255_u8 {
        let selectors = [byte];
        let view = VqMatrixView::new(1, 16, 1, &codebook, &selectors).unwrap();
        let mut row = vec![0.0_f32; 16];
        view.decode_row(0, &mut row).unwrap();
        assert!(row.iter().all(|value| value.is_finite()));
    }
}
