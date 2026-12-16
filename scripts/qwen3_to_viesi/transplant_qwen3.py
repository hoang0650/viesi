"""Transplant all 36 Qwen3-8B layers one-to-one into VIESI."""
from scripts.llama3_to_viesi.common import make_config
from scripts.llama3_to_viesi.transplant import main as transplant_main

ATTENTION = (8, 17, 26, 35)
GLOBAL = (17, 35)
TEACHER = "Qwen/Qwen3-8B"


def config_36():
    return make_config(vocab=151936, hidden=4096, layers=36, intermediate=12288,
                       heads=32, latent=512, interval=9, global_layers=GLOBAL,
                       qk_norm=True)


def main(argv=None):
    transplant_main(argv, config_factory=config_36)


if __name__ == "__main__":
    main()
