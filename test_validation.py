import pandas as pd
import pytest
from src.validation import validate_frame
from src.config import INPUT_COLUMNS

VALID = {
 "concurrent_sessions": 500, "uplink_utilization": 75.0,
 "available_capacity": 500.0, "packet_loss": 2.0,
 "background_traffic": 120.0, "access_point_load": 60.0,
 "redundancy_available": 1, "exam_session": 1
}

def test_valid_record():
    assert validate_frame(pd.DataFrame([VALID]))

def test_invalid_packet_loss_rejected():
    bad = VALID.copy()
    bad["packet_loss"] = 8.1
    with pytest.raises(ValueError, match="packet_loss"):
        validate_frame(pd.DataFrame([bad]))

def test_non_positive_capacity_rejected():
    bad = VALID.copy()
    bad["available_capacity"] = 0
    with pytest.raises(ValueError, match="available_capacity"):
        validate_frame(pd.DataFrame([bad]))
