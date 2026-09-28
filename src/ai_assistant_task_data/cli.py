import click

from ai_assistant_task_data.merge import merge
from ai_assistant_task_data.requests_gen import check, draw, export, label, write


@click.group()
def cli() -> None:
    """Teacher-task rows for the AI Assistant fine-tuning set."""


cli.add_command(label)
cli.add_command(draw)
cli.add_command(write)
cli.add_command(check)
cli.add_command(export)
cli.add_command(merge)
