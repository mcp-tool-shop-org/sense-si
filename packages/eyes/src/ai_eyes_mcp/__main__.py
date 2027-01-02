"""Parse CLI options before importing the STDIO server or its dependencies."""

import argparse

from ai_eyes_mcp import __version__


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ai-eyes", description="Start the ai-eyes MCP server over STDIO.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)

    from ai_eyes_mcp.server import main as serve

    serve()


if __name__ == "__main__":
    main()
