# Interactive Dynamic and Iterative Spanning Forest (iDISF)

![License: MIT](https://img.shields.io/badge/license-MIT-blue) ![C](https://img.shields.io/badge/language-C-lightgrey) ![Python 3](https://img.shields.io/badge/python-3-blue)

Code of the paper *"Towards Interactive Image Segmentation by Dynamic and Iterative Spanning Forest"* (DGMM 2021). This repository contains the iDISF implementation and a graphical tool for interactive image segmentation.

<img src="person1.jpg" width="300" alt="Example image">

## iDISF

Starting from an image labeled with scribbles, iDISF oversamples background seeds and, over the iterations, computes superpixels and removes the ones considered irrelevant. Two removal strategies are available:

- **Removal by class:** the algorithm runs a given number of iterations.
- **Removal by relevance:** the algorithm stops when it reaches the desired number of superpixels.

Several path-cost functions are available, from color distance to gradient-based costs.

**Languages:** C (implementation) and Python 3 (wrapper and interface).

## Requirements

- OpenMP
- Python 3

## Compiling and cleaning

- Compile: `make`
- Remove the generated files: `make clean`

## Installing the Python interface

1. Install tkinter: `sudo apt-get install python3-tk`
2. We recommend installing the Python packages with pipenv:
   - Install pipenv: `pip3 install pipenv`
   - Create the virtual environment and install the packages from the Pipfile: `pipenv install`
   - Install the iDISF package (run `make` first): `cd python3/; pipenv run python3 -m pip install . ; cd ..`

Without a virtual environment, install the iDISF package with: `cd python3/; python3 -m pip install . ; cd ..`

If the installation fails because a file is not found, check the paths in `python3/setup.py`.

The interface needs these Python packages: Pillow, NumPy, SciPy, opencv-python, opencv-contrib-python, Higra, Matplotlib, Pydicom, and ttkthemes.

## Running

### iDISF only

- C demo: `./bin/iDISF_demo`
- Command options: `./bin/iDISF_demo --help`
- Python demo: `python3 iDISF_demo.py`

### Interface

- With pipenv: `pipenv run python3 iDISF.py`
- Without a virtual environment: `python3 iDISF.py`

The interface offers iDISF and watershed segmentation. The watershed uses the [Higra](https://github.com/higra/Higra) package.

## Cite

If this work was useful for your research, please cite our paper:

```bibtex
@InProceedings{barcelos2021towards,
  title={Towards Interactive Image Segmentation by Dynamic and Iterative Spanning Forest},
  author={Barcelos, Isabela Borlido and Bel{\'e}m, Felipe and Miranda, Paulo and Falc{\~a}o, Alexandre Xavier and do Patroc{\'\i}nio, Zenilton KG and Guimar{\~a}es, Silvio Jamil F},
  booktitle={International Conference on Discrete Geometry and Mathematical Morphology (DGMM)},
  publisher={Springer International Publishing},
  pages={351--364},
  year={2021}
}
```

## Contact

Feel free to contact the authors about unexpected behavior (e.g., bugs).

- Isabela Borlido: isabela_borlido@hotmail.com
- Felipe C. Belém: felipe.belem@ic.unicamp.br
- Zenilton K. G. do Patrocínio Jr.: zenilton@pucminas.br
- Alexandre X. Falcão: afalcao@ic.unicamp.br
- Silvio J. F. Guimarães: sjamil@pucminas.br

## License

MIT. See [LICENSE](LICENSE).
