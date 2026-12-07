## For the original publications of NNGP and Thera, please refer to the following publications and citation information at the bottom. 

[**Deep Neural Networks as Gaussian Processes**](https://arxiv.org/abs/1711.00165)
[**Thera: Aliasing-Free Arbitrary-Scale Super-Resolution with Neural Heat Fields**](https://openreview.net/forum?id=GU8YOfmqyg)


## Title
Evaluating the Impact of Image Super-Resolution on NNGP Classification Performance

## Abstract
Image super-resolution (SR) enhances spatial resolution and visual quality, but its impact on neural network Gaussian process (NNGP) classification performance remains unclear. This study hypothesized that increasing image resolution using Thera would improve NNGP classification accuracy by enhancing discriminative image features and evaluated this hypothesis using MNIST, CIFAR-10, and Histopathologic Cancer Detection datasets with Tanh and ReLU activation functions. Among the 63 successfully completed super-resolution experiments, 30.2% demonstrated improved classification accuracy and 68.3% exhibited reduced accuracy, with maximum relative improvements of 0.70%, 1.26%, and 0.63% for MNIST, CIFAR-10, and Histopathologic Cancer Detection, respectively. These findings suggest that increasing spatial resolution alone does not guarantee improved NNGP classification performance and that the effectiveness of super-resolution may depend on dataset characteristics, activation functions, and the preservation of discriminative information.

## Workflow

[Research workflow diagram](output/Figures/workflow.png)

Experimental workflow for evaluating the impact of Thera-generated super-resolution images on NNGP classification performance. Only ×4 super-resolution was applied to the cancer detection dataset.


## Super-resolution image comparison

[Super-resolution image comparison](output/Figures/Figure1.png)

Representative examples of original-resolution and Thera-generated super-resolution images from (A) MNIST, (B) CIFAR-10, and (C) Histopathologic Cancer Detection datasets. Upscaling factors of ×2, ×4, and ×6 were applied to MNIST and CIFAR-10 images, while an upscaling factor of ×4 was applied to histopathological images.

## Key findings

[Key results](output/Figures/key_results.png)

Higher image resolution and improved visual appearance do not necessarily translate into higher NNGP classification accuracy. The effectiveness of super-resolution appears to depend on dataset characteristics, activation functions, kernel representations, and the preservation of discriminative information rather than spatial resolution alone.

- Super-resolution did not consistently improve NNGP classification performance. Among the 63 successfully completed super-resolution configurations, 19 (30.2%) demonstrated improved accuracy, 43 (68.3%) exhibited reduced accuracy, and one (1.6%) showed unchanged performance.

- MNIST exhibited minimal sensitivity to super-resolution. Relative accuracy ranged from 0.9899 to 1.0070. The maximum relative improvement was 0.70%, achieved using ×2 super-resolution with Tanh activation and 200 training samples.

- CIFAR-10 demonstrated the most favorable response to super-resolution. The maximum relative improvement was 1.26%, increasing classification accuracy from 47.50% to 48.10% using ×2 super-resolution with Tanh activation and 5,000 training samples.

- Histopathologic Cancer Detection generally exhibited reduced classification performance. Nine of the ten completed super-resolution configurations produced lower accuracy than their corresponding original-resolution baselines. The maximum relative improvement was 0.63%, while the largest relative reduction was 3.42%.

- Tanh activation exhibited a more favorable response to super-resolution than ReLU. Super-resolution improved classification accuracy in 46.9% of completed Tanh configurations, compared with only 12.9% of completed ReLU configurations.

- Higher upscaling factors were associated with increased experiment termination rates. Of the 84 planned super-resolution configurations, 21 (25.0%) were terminated. Termination rates increased from 0% for ×2 to 19.4% for ×4 and 58.3% for ×6, suggesting potential computational resource limitations.

- Increasing input dimensionality did not guarantee better classification performance. Despite increasing the number of input pixels by factors of 4, 16, and 36 through ×2, ×4, and ×6 upscaling, respectively, the observed classification improvements remained marginal.

Summary of key performance metrics
Metric |	MNIST |	CIFAR-10 |	Cancer Detection
Maximum original-resolution accuracy |	98.20% |	48.70% |	67.60%
Maximum super-resolution accuracy |	97.87% |	48.30% |	66.80%
Maximum relative improvement |	+0.70% |	+1.26% |	+0.63%
Maximum relative reduction |	−1.01% |	−1.34% |	−3.42%
Improved configurations |	6/34 |	12/19 |	1/10
Termination rate |	5.56% |	47.22% |	16.67%



## Environment setup

### Download Neural Gaussian Process Github Repo
git clone https://github.com/RachelTutmaherCox/neural-Gaussian-process.git

cd neural-Gaussian-process

source venv/bin/activate

pip install -r requirements.txt

### Running the NNGP experiment
1. Open PowerShell in your cloned repository
    cd <path to your cloned nngp folder>

2. Launch the container (mounts your repository as /nngp)
    docker run --platform linux/amd64 -it -v "${PWD}:/nngp" tensorflow/tensorflow:1.15.0-py3 bash

3. Run these commands inside the container
    cd /nngp

    sed -i 's/\bxrange\b/range/g' *.py

    python run_experiments.py \
          --dataset=mnist\                 # mnist, cifar10 or cancer. Default=mnist
          --scale=1                        # for mnist, scale = 1,2,4, or 6. for cifar10, scale=1,2, or 4. for cancer, scale=4. Default=1
          --num_train=100 \                # num_train used is 100 - 5000
          --num_eval=3000 \                # 3000 for mnist, 1000 for cifar10 and 500 for cancer
          --hparams='nonlinearity=relu, depth=100,weight_var=1.79,bias_var=0.83' \      # This can be adjusted.



## Declaration
AI was used to check and improve the grammar and expression of this manuscript, as the author is a non-native English speaker and is still developing proficiency in English. However, all ideas, study plans, analyses, and the original manuscript were developed and written by the author. 


## Contact
Myeongseon Lee, myeongseon.lee@colorado.edu

## Citation
```
  @article{
    lee2018deep,
    title={Deep Neural Networks as Gaussian Processes},
    author={Jaehoon Lee, Yasaman Bahri, Roman Novak, Sam Schoenholz, Jeffrey Pennington, Jascha Sohl-dickstein},
    journal={International Conference on Learning Representations},
    year={2018},
    url={https://openreview.net/forum?id=B1EA-M-0Z},
  }

  @article{becker2025thera,
    title={Thera: Aliasing-Free Arbitrary-Scale Super-Resolution with Neural Heat Fields},
    author={Alexander Becker and Rodrigo Caye Daudt and Dominik Narnhofer and Torben Peters and Nando Metzger and Jan Dirk Wegner and Konrad Schindler},
    journal={Transactions on Machine Learning Research},
    issn={2835-8856},
    year={2025},
    url={https://openreview.net/forum?id=GU8YOfmqyg},
    note={}
    }
```

## Note

This is not an official Google product.
