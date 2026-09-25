"""Teacher-task rows for the AI Assistant fine-tuning set."""

from ai_assistant_task_data.fine_tuning import ensure_on_path

# Every submodule imports from the fine-tuning checkout, and importing any of
# them runs this first, so the path is in place before their imports resolve.
ensure_on_path()

__version__ = "0.1.0"
