from pathlib import Path


class Config:
    BASE_DIR = Path(__file__).parent.parent.parent
    DATA_DIR = BASE_DIR / "data"
    LOGS_DIR = BASE_DIR / "logs"
    EXPERIMENTS_OUTPUT_DIR = BASE_DIR / "experiments_output"

    RANDOM_SEED = 42
    DEFAULT_N_CLUSTERS = 3
    RISK_THRESHOLD = 0.5
    SHAP_TOP_N = 5
    CV_FOLDS = 5
    TEST_SIZE = 0.2

    # Пути создаются автоматически при импорте
    EXPERIMENTS_OUTPUT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    def __init__(self):
        # Автоматическое создание всех необходимых папок
        for directory in [
            self.DATA_DIR,
            self.EXPERIMENTS_OUTPUT_DIR,
            self.EXPERIMENTS_OUTPUT_DIR / "runs",
            self.EXPERIMENTS_OUTPUT_DIR / "summary",
        ]:
            directory.mkdir(parents=True, exist_ok=True)


config = Config()
