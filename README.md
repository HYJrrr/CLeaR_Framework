# CLeaR: **C**ontinual **Lea**rning Framewokr for **R**egression Tasks

This repository contains the Python implementation of the CLeaR (Continual Learning for Regression Tasks) framework The code in this repository was used to produce the results reported in our recent ECML PKDD Workshop paper:
```
Towards Continuous Power Forecasting: Practical Continual Learning for Real-World Energy Systems in Nonstationary Time Series
Authors: Yujiang He, Frederic Uhrweiller, and Bernhard Sick.
Preprint: https://arxiv.org/abs/2606.24955
```
The joint workshop merging “ML4EMS: Machine Learning for Energy and Material Science: From Theory to Industry Applications” and “International Workshop on Machine Learning for Scientific Discovery in Advanced Materials” @ The European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases (ECML PKDD 2026), Naples, Italy
## Installation
1. Clone the repository
2. Position yourself in the folder
```
cd ./
```
3. Install the package
```
pip install -e .
```

## Steps to run the CI tests locally

1. Create and activate your virtual environment
2. Install torch, pytest, pytest-cov, flake8 and safety within the environment
```
pip install torch pytest pytest-cov flake8 safety
```
3. Install the clear package
```
pip install -e .
```
4. Run the CI tests
```
pytest tests/ -v --cov=clear --cov-report=xml
```
5. Run the lint tests
```
flake8 clear/ tests/
```
5. Run the safety checks
```
safety check
```
6. Run the performance check
```
python -c "import torch; from clear.models.autoencoder import AutoEncoder; import time; ae = AutoEncoder(1000, [5, 4, 3]); x = torch.randn(10000, 1000); start = time.time(); ae(x); print(f'Inference time: {time.time() - start}s')"
```
## Experimental Dataset
The experiments were conducted on the public dataset (*HessianLoad*). Please request on the access to the data via the link: https://www.uni-kassel.de/eecs/ies/downloads.html

## Related Work
The CLeaR framework was also used in our previous research work. Please also considering citing with the following BibTex if the code is useful for your research:
```
@article{HS21,
  author = {He, Yujiang and Sick, Bernhard},
  journal = {AI Perspectives},
  keywords = {imported isac-www},
  month = {jul},
  number = 1,
  pages = 2,
  title = {CLeaR: An adaptive continual learning framework for regression tasks},
  volume = 3,
  year = 2021
}
```
```
@inproceedings{he2021toward,
  title={Toward application of continuous power forecasts in a regional flexibility market},
  author={He, Yujiang and Huang, Zhixin and Sick, Bernhard},
  booktitle={2021 international joint conference on neural networks (IJCNN)},
  pages={1--8},
  year={2021},
  organization={IEEE}
}
```
If you use this repository, or parts of its code, in your research, please cite the relevant publication(s) listed below. This code sharing is intended for research and educational purposes. Users are responsible for validating its suitability before deploying it in production or safety-critical applications.