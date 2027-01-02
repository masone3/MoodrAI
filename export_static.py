import argparse
import os

from codebase.catalogue import open_db
from codebase.catalogue_page import render_page


def main():
    parser = argparse.ArgumentParser(description="Generate static HTML snapshot")
    parser.add_argument("--out", default="docs/", help="Output directory")
    parser.add_argument("--db", required=True, help="Database path")
    parser.add_argument("--allowlist", type=int, action="append",
                        help="Track id to include (repeatable)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    conn = open_db(args.db)
    try:
        html_content = render_page(conn, allowlist=args.allowlist)
    finally:
        conn.close()

    output_path = os.path.join(args.out, "index.html")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Generated static HTML at {output_path}")


if __name__ == "__main__":
    main()