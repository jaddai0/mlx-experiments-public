"""Keep GPU work explicit. Use --metal after reserving the device."""
import sys
import mlx.core as mx

mx.set_default_device(mx.gpu if '--metal' in sys.argv else mx.cpu)

def pytest_addoption(parser):
    parser.addoption('--metal', action='store_true', help='Use the Apple GPU for kernel tests')
