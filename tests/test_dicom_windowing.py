from src.domain_extensions.dicom_windowing import DicomWindowNormalizer


def test_dicom_window_clamping():
    norm = DicomWindowNormalizer(center=50.0, width=100.0)
    out = norm.normalize([-100.0, 0.0, 50.0, 100.0, 500.0])
    assert out == [0.0, 0.0, 0.5, 1.0, 1.0]
