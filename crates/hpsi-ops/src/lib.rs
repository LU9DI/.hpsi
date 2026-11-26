#[cfg(test)]
mod orient_tests;

mod activation;
pub mod attention_mask;
pub mod integration;
pub mod loader;
mod model_import;
mod model_import_writer;
mod orientation;
mod projection;
mod safetensors;
pub mod sha256;
mod vq;

pub use activation::{
    ActivationCalibration, CalibrationError, WeightOrientation, WeightOrientationSource,
};
pub use attention_mask::{MaskError, MaskFailure, MaskIdentity, MaskSet};
pub use integration::{
    BoundaryEvidence, CheckpointExpectation, CheckpointIdentity, ContainerSnapshot, Coverage,
    CoverageRow, EMBEDDING_TABLE, EmbeddingBinding, ExperimentalIntegration, IntegrationError,
    IntegrationFailure, IntegrationLimits, IntegrationPhases, MAX_LOOKUP_OUTPUT_BYTES,
    MAX_LOOKUP_ROWS, OUTPUT_EMBEDDING, coverage_matrix,
};
pub use loader::{
    LoadError, LoadFailure, LoadPhases, LoadedModel, LoadedTensor, LoaderLimits,
    MAX_RESIDENT_BYTES, QuantizedSource, SafeLoader, ShapeAnchor, document_dtype, loads_as_payload,
};
pub use model_import::{
    CalibratedModelImportPlan, CalibrationProvenance, ModelImportPlan, PlannedTensor,
    TensorDisposition, UnsupportedTensorPolicy,
};
pub use model_import_writer::{
    ManifestBinding, write_model_import_to_hpsi, write_model_import_to_hpsi_bound,
    write_model_import_to_hpsi_calibrated, write_model_import_to_hpsi_path,
    write_model_import_to_hpsi_path_bound, write_model_import_to_hpsi_path_calibrated,
    write_model_import_to_hpsi_path_calibrated_bound,
};
pub use orientation::manifest_v3;
pub use orientation::{
    ARCHITECTURE_MANIFEST_FORMAT, ARCHITECTURE_MANIFEST_VERSION, ArchitectureExpectation,
    ArchitectureFacts, EntryLayout, LayoutContext, LayoutViolation, ManifestIdentity,
    ManifestRules, OrientationAssurance, OrientationAudit, OrientationError, ResolvedVqTensor,
    RoleAssurance, RoleConfidence, RoleConflict, RoleEvidence, RoleResolution,
    RoleResolutionOrigin, RoleResolutionPolicy, RoleState, RuleBreach, RuleBreachKind,
    RuleSeverity, TensorOrientationFacts, TensorRole, UnknownTensorPolicy, audit_container,
    check_manifest_rules, resolve_vq_layout, validate_entry_layout,
};
pub use projection::{
    ProjectionCandidate, ProjectionError, discover_projection_candidates,
    try_discover_projection_candidates,
};
pub use safetensors::{SafeTensorError, SafeTensorFile, SafeTensorInfo, TransposedFloatReader};

pub use vq::{
    CODEBOOK_SIZE, GROUP_SIZE, LookupExecutor, LookupLayout, ProjectionExecutor, ProjectionLayout,
    VqConfig, VqError, VqHpsiExportOptions, VqMatrix, VqMatrixView, VqTensorNames,
    lookup_hpsi_rows, matvec_hpsi_rows,
};
