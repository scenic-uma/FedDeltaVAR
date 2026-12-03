import subprocess

from pathlib import Path

def generate_node_tls_cert(node_dir: Path, host: str = "localhost") -> None:
    """
    Generates a self-signed TLS certificate and private key for this node,
    stored in its own folder when the dataset is partitioned.
    """
    tls_dir = node_dir / "tls"
    tls_dir.mkdir(parents=True, exist_ok=True)

    cert_path = tls_dir / "cert.pem"
    key_path = tls_dir / "key.pem"

    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", str(key_path),
            "-out", str(cert_path),
            "-days", "365", "-nodes",
            "-subj", f"/CN={host}",
        ],
        check=True,
        capture_output=True,
    )