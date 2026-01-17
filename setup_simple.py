from setuptools import setup, find_packages

setup(
    name='IQEval',
    version='1.0.0',
    author='IQEval Team',
    author_email='',
    description='A multi-agent system for evaluating instruction quality',
    packages=find_packages(),
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.8',
    install_requires=[
        'numpy',
        'tqdm',
    ],
)