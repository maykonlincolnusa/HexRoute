import h3
import numpy as np

from ml_risk.features import RISK_FEATURE_COLUMNS, StructuralFeatures
from ml_risk.scorer import RiskScorer
from ml_risk.train import generate_synthetic_risk_dataset, train_risk_models
from ml_wrong_way.detector import WrongWayDetectionPipeline
from ml_wrong_way.topology_auditor import TopologyAuditor
from ml_wrong_way.train import train_wrong_way_model


def test_model_a_training_and_ensemble_inference(tmp_path):
    df = generate_synthetic_risk_dataset(n_cells=60, seed=7)
    metrics = train_risk_models(
        gold_df=df,
        output_dir=tmp_path,
        epochs=4,
        batch_size=64,
        device="cpu",
    )
    assert (tmp_path / "model_a_nn.pt").exists()
    assert (tmp_path / "feature_scaler.json").exists()
    assert metrics["ensemble_metrics"]["rmse"] < 0.35

    scorer = RiskScorer(model_path=tmp_path)
    scorer.load()
    assert scorer.is_loaded

    x = df[list(RISK_FEATURE_COLUMNS)].head(5).to_numpy(dtype=np.float32)
    preds = scorer.predict_feature_matrix(x)
    assert len(preds) == 5
    assert all(0.0 <= float(p) <= 1.0 for p in preds)

    # Backwards-compatible StructuralFeatures call
    sf = StructuralFeatures(
        h3_index=h3.latlng_to_cell(42.5063, 1.5218, 9),
        road_class_rank=0.4,
        lane_count=1.0,
        estimated_width_m=4.5,
        has_lighting_ratio=0.1,
        dead_end_density=0.5,
        intersection_degree=1.5,
        speed_limit_kmh=30.0,
        sidewalk_ratio=0.2,
        building_density=0.3,
    )
    res = scorer.predict_structural([sf])
    assert sf.h3_index in res
    assert 0.0 <= res[sf.h3_index] <= 1.0


def test_topology_auditor_and_model_b_training_fusion(tmp_path):
    cell = h3.latlng_to_cell(-23.5505, -46.6333, 9)
    ways = [
        {
            "osm_way_id": 111,
            "h3_res9": cell,
            "highway": "residential",
            "oneway": "yes",
            "access": "yes",
            "motor_vehicle": "yes",
            "is_dead_end": 1.0,
        },
        {
            "osm_way_id": 222,
            "h3_res9": cell,
            "highway": "footway",
            "oneway": "yes",
            "access": "yes",
            "motor_vehicle": "yes",
            "is_dead_end": 0.0,
        },
    ]
    findings = TopologyAuditor.audit_ways(ways)
    issue_types = {f.issue_type for f in findings}
    assert "oneway_dead_end_trap" in issue_types
    assert "invalid_car_access_tag" in issue_types

    metrics_b = train_wrong_way_model(
        gold_seq_df=None,
        output_dir=tmp_path,
        epochs=5,
        device="cpu",
    )
    assert (tmp_path / "model_b_seq.pt").exists()
    assert metrics_b["roc_auc"] >= 0.85

    pipeline = WrongWayDetectionPipeline(model_path=tmp_path / "model_b_seq.pt")
    pipeline.load()
    assessment = pipeline.assess_way(
        osm_way_id=111,
        h3_index=cell,
        osm_oneway_tag="yes",
        edge_bearing_deg=90.0,
        observed_headings=[270.0] * 12,
        topology_findings=[f for f in findings if f.osm_way_id == 111],
        has_osmose_oneway_issue=True,
    )
    assert assessment.status == "confirmed"
    assert assessment.confidence >= 0.72
