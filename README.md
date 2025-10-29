
<a id="TMP_73df"></a>

# Image Deblurring using inverse and regularization methods

This project explores image deblurring using three numerical approaches:

-  Naive inversion 
-  Tikhonov regularization 
-  Landweber iteration 

The goal is to compare their performance and understand how regularization helps address ill\-conditioned inverse problems in image processing.

<a id="TMP_6022"></a>

# Overview

Images often become blurred due to motion or focus errors. Recovering the original image involves solving linear inverse problem of the form:

 $$ V^{blur} =rd(HV^{orig} ) $$ 

where $H$ represents the blurring operator. Because $H$ is often ill\-conditioned, directly inverting it amplifies noise and leads to poor results. This project is for educational purposes and implements three reconstruction to analyse these effects.

<p align="center">
<img src="Report/report_media/image_0.png" width="500"/>
</p>

# Implementation

The code is written in **Matlab**. A more detailed report can be found in `Report/report.md`. It uses the following key scripts: 

|||
| :-- | :-- |
| **File**  | **Description**   |
| `p2setup.m`  | Loads the blurred image and creates the blurring matrix $H$   |
| `p2naive.m`  | Performs naive inversion   |
| `p2tikhonov.m`  | Performs Tikhonov regularization with parameter $\beta$   |
| `p2landweber.m`  | Performs iterative Landweber reconstruction   |
| `p2image.m`  | Displays original and reconstructed images   |

# Methods
## 1. Naive inversion

This method attempts to directly compute:

 $$ V^{naive} =H^{-1} V^{blur} $$ 

Due to rounding errors and the high condition number of $H$, the reconstructed image contains significant noise.


 **Condition number of** $H$: 19061813


**Observation**: Direct inversion is highly sensitive to noise.

<p align="center">
<img src="Report/report_media/figure_0.png" width="500"/>
</p>

## 2.Tikhonov regularization

The Tikhonov regularization method stabilizes the inversion by adding a penalty term:

 $$ V^{tik} =\arg \min_V \|HV-V^{blur} {\|}_F^2 +\beta^2 \|V{\|}_F^2 $$ 

Varying $\beta$ demonstrates the trade\-off between noise reduction and sharpness.

|||
| :-- | :-- |
| $\beta$ **value**   | **Results**   |
| $\displaystyle 10^{-1}$  | Too smooth, the image remains blurry   |
| $\displaystyle 10^{-2}$  | Best trade\-off, clear reconstruction   |
| $\displaystyle 10^{-3}$  | Noisy output due to overfitting   |

<p align="center">
<img src="Report/report_media/figure_1.png" width="500"/>
</p>

## 3.Landweber iteration

This iterative approach refines the image as:

 $$ V^{(k+1)} =V^{(k)} +\alpha H^T (V^{blur} -HV^{(k)} ) $$ 

with proper choice of step size $\alpha$ and number of iteration $n$, convergence is achieved.

|||
| :-- | :-- |
| **Parameters**  | **Results**   |
| $\displaystyle \alpha =2,n=10$  | Slight improvement   |
| $\displaystyle \alpha =2,n=100$  | Good reconstruction   |
| $\displaystyle \alpha =2,n=1000$  | High quality result comparable to Tikhonov regularization   |

<p align="center">
<img src="Report/report_media/figure_3.png" width="500"/>
</p>

# Results and discussion

Tikhonov regularization offers the best balance between quality and efficiency. Landweber iteration provides comparable results but requires significantly more iterations.

||||
| :-- | :-- | :-- |
| **Method**  | **Time (s)**  | **Result Summary**   |
| Naive inversion  | 21  | Very noisy   |
| Tikhonoc regularization  | 34  | Clear, stable reconstruction   |
| Landweber  | 298  | High quality but computationally expensive   |

<p align="center">
<img src="Report/report_media/figure_4.png" width="500"/>
</p>
