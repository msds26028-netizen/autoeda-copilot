"""AutoEDA Copilot: automated exploratory data analysis, data-quality checks,
baseline modelling and AI-written insights for any CSV file."""
from .profiling import profile_dataframe, cleaning_script, quality_score, detect_task
from .modeling import run_baselines
from .insights import generate_insights

__version__ = "1.0.0"
