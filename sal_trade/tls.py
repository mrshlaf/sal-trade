import importlib
import os
import ssl
from pathlib import Path


class TLSConfigurationError(ValueError):
    pass


def create_tls_context():
    try:
        truststore = importlib.import_module("truststore")
    except ImportError:
        context = ssl.create_default_context()
    else:
        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.verify_mode = ssl.CERT_REQUIRED
    context.check_hostname = True
    bundle = os.environ.get("SAL_TRADE_CA_BUNDLE") or os.environ.get("FREQTRADE_MT5_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
    if bundle:
        path = Path(bundle).expanduser()
        if not path.is_file():
            raise TLSConfigurationError("File CA tidak ditemukan. Periksa SAL_TRADE_CA_BUNDLE/FREQTRADE_MT5_CA_BUNDLE/SSL_CERT_FILE.")
        try:
            context.load_verify_locations(cafile=str(path))
        except (OSError, ssl.SSLError) as error:
            raise TLSConfigurationError("File CA tidak dapat dibaca sebagai sertifikat PEM yang valid.") from error
    return context


def tls_backend(context):
    return "native system trust store" if type(context).__module__.startswith("truststore") else "Python/OpenSSL trust store"
