#!/usr/bin/env python3
# extract_referred.py
#
# 用法:
#   python extract_referred.py input.json output.json
#   如果省略 output.json，则默认写入 input_referred.json

import json
import sys
from pathlib import Path

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_referred.py <input.json> [output.json]")
        sys.exit(1)

    in_path  = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 \
               else in_path.with_name(in_path.stem + '_referred.json')

    # 1. 读取原始列表
    with in_path.open('r', encoding='utf-8') as f:
        data = json.load(f)           # 期待 data 是 list[dict]

    # 2. 过滤 "task" == "referredobjectdescription"
    filtered = [item for item in data
                if item.get('task') == 'referredobjectdescription']

    # 3. 写回文件
    with out_path.open('w', encoding='utf-8') as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    print(f"Extracted {len(filtered)} items → {out_path}")

if __name__ == "__main__":
    main()
