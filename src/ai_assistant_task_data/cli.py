import click

from ai_assistant_task_data.merge import merge


@click.group()
def cli() -> None:
    """Teacher-task rows for the AI Assistant fine-tuning set."""


cli.add_command(merge)
