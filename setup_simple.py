from setuptools import setup, find_packages

setup(
    name='AdaP-CoIS',
    version='1.0.0',
    author='AdaP-CoIS Team',
    author_email='',
    description='An Adaptive Planner-Guided Multi-Agent Collaborative Framework for Instruction Data Selection',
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