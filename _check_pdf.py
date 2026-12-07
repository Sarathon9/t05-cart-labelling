# -*- coding: utf-8 -*-
import importlib.util

for m in ("pypdf", "fitz", "pdfplumber", "PyPDF2"):
    print(m, bool(importlib.util.find_spec(m)))
