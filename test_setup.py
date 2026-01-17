#!/usr/bin/env python
# -*- coding: utf-8 -*-

from setuptools import setup, find_packages
import os

print("Testing setup.py...")

# 测试find_packages()
print("\nFinding packages...")
packages = find_packages()
print(f"Found packages: {packages}")

# 测试读取README.md
print("\nReading README.md...")
with open(os.path.join(os.path.dirname(__file__), 'README.md'), 'r', encoding='utf-8') as f:
    long_description = f.read()
print(f"README.md length: {len(long_description)} characters")

print("\nSetup.py test completed successfully!")
