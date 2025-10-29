
<a id="TMP_73df"></a>

# Image Deblurring
<!-- Begin Toc -->

## Table of Contents
&emsp;[1. Introduction](#TMP_4f1f)
 
&emsp;[2. Description of the methods](#TMP_9b02)
 
&emsp;&emsp;[2.1 A naive method](#TMP_885b)
 
&emsp;&emsp;[2.2 Tikhonov regularization](#TMP_476f)
 
&emsp;&emsp;[2.3 Landweber iteration](#TMP_66bd)
 
&emsp;[Conclusions](#TMP_9531)
 
<!-- End Toc -->
<a id="TMP_4f1f"></a>

# 1. Introduction

Systems of linear equations exist almost everywhere both in mathematics and in applications. Numerical and mathematical treatment and analysis of such problems lie behind this project. Remember that in reality we always meet with some kind of errors, errors in the input data due e.g. to the inherent imperfections of physical measurements, roundoff errors if we calculate with numbers whose representation is restricted to a finite number of digits, as is usually the case, and approximation errors because nearly all methods or models will not be exact or yield exact solutions of a given problem. Remember that many problem have to be reformulated so that the existing theory can be applied while it is also possible to investigate the problem at hand from scratch. The former is more common in practice. The aim of this project to recover a blurred image. Hopefully this leads to a better understanding of the above\-mentioned issues and provide some insights on how to deal with a practical problem. The image below is a blurred version of a beautiful picture I took from some website.


![image_0.png](./report_media/image_0.png)


The objective of this educational project is to reconstruct the image by three different methods and analyze their behaviour. To make the procedure of solving the problem more accessible we describe how the blurred image above has been created. To remind, images in Matlab are represented as three\-dimensional arrays of size height  width 3, where the three layers represent the red, green, and blue color intensities at each pixel. The blurred image file in the Figure has eight\-bit color depth, which means that each of the RGB values is represented as an integer between 0 and 255 (inclusive). For convenience, we will reshape these three\-dimensional arrays into matrices with height width rows and three columns, with the columns representing red, green, and blue color intensities as floating point numbers (still between 0 and 255). So the image above was created from an original picture by Matlab commands:

```
h = fspecial('motion',100,25);
im1=imread('Figure/img_orig.jpg');
im2=imfilter(im1, h);
imwrite(im2,'Figure/blurry.png');
```

These commands simulate motion blur at an angle of 25 degrees over a line about 100 pixels long. This is a linear transformation, which can be written as

 $$ V^{blur} =rd(HV^{orig} ) $$ 

with

 $$ V^{orig} =\Big(v_{red}^{orig} ~v_{green}^{orig} ~v_{blue}^{orig} \Big) $$ 

and $V^{blur}$ have same size. Here the function $rd()$ means roundoff of every color intensity to 8 bits (that is to an integer between 0 och 255). If everything were carried out exactly (no noise, no roundoff to eight bits) we could easily reconstruct the original image by computing $H^{-1} V^{blur}$, and hence this project would not be meaningful.


The blurred image above is given as the file `blurry.png`. To get started and for the purpose of this project, an additional file `p2setup.m` is provided in order to load the image and to form the blurring matrix $H$. To help with I also include the m\-files `p2image.m` for displaying an image (loaded or reconstructed) and `p2runner.m` running the three methods, saves images, and reports run times.


In the following, we implement three methods: the Tikhonov regularization, the Landweber iteration and a naive method, to recover the original image and analyse their behaviour.

<a id="TMP_9b02"></a>

# 2. Description of the methods

First of all, we import code and blurry image.

```matlab
addpath("./Code")
[imblurd, height, width, H] = p2setup();
```
<a id="TMP_885b"></a>

## 2.1 A naive method

The simplest reconstruction method is to solve the system equations directly as:

 $$ V^{naive} \approx H^{-1} V^{blur} $$ 

We implemented this in the function *p2naive()* that takes the blurry image and $H$ matrix and it returns the deblurred image.

```matlab
tic; imresult_naive = p2naive(imblurd, H); t1 = toc;
p2image(imresult_naive, height,width)
title("Reconstructed image with the naive method")
```

![figure_0.png](./report_media/figure_0.png)

The reconstructed image looks very noisy. This can be explained by the round off that introduces noise in the computation of $V^{blur}$. This noise is then multiplied by the coefficents of $H$.


Let us estimate this artificial noise addition by giving an estimated bound on $\frac{\|HV^{orig} -V^{blur} {\|}_F }{\|V^{blur} {\|}_F }$.


Let consider that $V^{blur} \approx HV^{orig}$ can be written as $V^{blur} =HV^{orig} +\Delta V^{blur}$ with $\Delta V^{blur}$ being the round off error.


Then we can define another related to $V^{orig}$ such that:

 $$ V^{orig} =H^{-1} V^{blur} +\Delta V^{orig} $$ 

By definition of $\Delta V^{orig}$ and $\Delta V^{blur}$ we have:

 $$ \Delta V^{orig} =H^{-1} \Delta V^{blur} =H^{-1} V^{blur} -V^{orig} $$ 

Then we can write the norm of the error related to the round off in $V^{blur}$ as:

 $$ \|\Delta V^{blur} {\|}_F =\|HV^{orig} -V^{blur} {\|}_F =\|H\Delta V^{orig} {\|}_F \le \|H{\|}_F \|\Delta V^{orig} {\|}_F $$ 

 $$ \|H^{orig} -V^{blur} {\|}_F \le \|H{\|}_F \|H^{-1} \Delta V^{blur} {\|}_F \le \|H{\|}_F \|H^{-1} {\|}_F \|\Delta V^{blur} {\|}_F $$ 

Finally, we can divide it by $\|V^{blur} {\|}_F$ to obtain the desired fraction:

 $$ \frac{\|HV^{orig} -V^{blur} {\|}_F }{\|V^{blur} {\|}_F }\le \|H{\|}_F \|H^{-1} {\|}_F \frac{\|\Delta V^{blur} {\|}_F }{\|V^{blur} {\|}_F } $$ 

By definition, $\|H{\|}_F \|H^{-1} {\|}_F$ is the condition number of $H$ and $\frac{\|\Delta V^{blur} {\|}_F }{\|V^{blur} {\|}_F }$ is the relative error in the value of $V^{blur}$.

```matlab
% Compute the condition number of H
disp("Condition number of H: " + condest(H))
```

```matlabTextOutput
Condition number of H: 19061813.7788
```


Even though the relative error related to the round off can be neglected, the value of the condition number can induce significant noise in the reconstructed image. According to the value of the condition number of $H$, this phenomenon is responsible for the result previously obtained  .

<a id="TMP_476f"></a>

## 2.2 Tikhonov regularization

The second method is based on Tikhonov regalurization problem:

 $$ V^{tik} =\arg \min_V \|HV-V^{blur} {\|}_F^2 +\beta^2 \|V{\|}_F^2 $$ 

which is equivalent to the least square problem in the following form:

 $$ V^{tik} =\arg \min_V \|\left(\begin{array}{c} H\newline \beta I \end{array}\right)V-\left(\begin{array}{c} V^{blur} \newline 0 \end{array}\right){\|}_F^2 $$ 


Using the fact that the largest singluar value of $H$ is just below one, let us estimate the size of the smallest singular value of $\left(\begin{array}{c} H\newline \beta I \end{array}\right)$ in the case of $\beta =10^{-2}$. To do this, we use its Gram matrix defined as:

 $$ G:={\left(\begin{array}{c} H\newline \beta I \end{array}\right)}^T \left(\begin{array}{c} H\newline \beta I \end{array}\right)=H^T H+\beta^2 I $$ 

Consider the singular value decomposition of $H=U\Sigma V^T$. The singular values of $\left(\begin{array}{c} H\newline \beta I \end{array}\right)$ are:

 $$ \sigma_i^2 \bigg(\left(\begin{array}{c} H\newline \beta I \end{array}\right)\bigg)=\sigma_i \bigg({\left(\begin{array}{c} H\newline \beta I \end{array}\right)}^T \left(\begin{array}{c} H\newline \beta I \end{array}\right)\bigg) $$ 

 $$ =\sigma_i \big(H^T H+\beta^2 I\big) $$ 

 $$ =\sigma_i \big(V\Sigma^T \Sigma V^T +\beta^2 I\big) $$ 

 $$ =\sigma_i \big(V(\Sigma^T \Sigma +\beta^2 I)V^T \big) $$ 

 $$ =\sigma_i^2 (H)+\beta^2 $$ 

In conclusion,

 $$ \sigma_i \bigg(\left(\begin{array}{c} H\newline \beta I \end{array}\right)\bigg)=\sqrt{\sigma_i^2 (H)+\beta^2 } $$ 

As the function is increasing with $\sigma_i (H)$, the $i^{\textrm{th}}$ largest singular value of $H$ gives the $i^{\textrm{th}}$ largest singular value of $\left(\begin{array}{c} H\newline \beta I \end{array}\right)$. Consider $\sigma_1 >\sigma_2 >...>\sigma_r \ge 0$ the singular values of $H$, then:

 $$ \min_i \sigma_i \bigg(\left(\begin{array}{c} H\newline \beta I \end{array}\right)\bigg)=\sqrt{\sigma_r^2 +\beta^2 } $$ 

 $$ =\sqrt{\frac{\sigma_1^2 }{\kappa^2 (H)}+\beta^2 } $$ 

If the largest singular value of $H$ is just below one and $\beta ={10}^{-2}$ together with the condition number $\kappa (H)$ estimated earlier, we can say that the smallest singular value of $\left(\begin{array}{c} H\newline \beta I \end{array}\right)$ is equivalent to $\beta^2$:

 $$ \min_i \sigma_i \bigg(\left(\begin{array}{c} H\newline \beta I \end{array}\right)\bigg)\approx \beta^2 =10^{-4} $$ 

Now let compute the reconstructed image from Tikhonov regularization for several values of $\beta$:

```matlab
% Original image
im1 = imread('Figure/img_orig.jpg');

% Reconstruction with beta = 10^-1
beta         = 10^(-1);
imresult_tik_1 = p2tikhonov(imblurd, H, beta);
```

```matlabTextOutput
n = 162180
lsqr converged at iteration 26 to a solution with relative residual 0.11.
lsqr converged at iteration 26 to a solution with relative residual 0.11.
lsqr converged at iteration 26 to a solution with relative residual 0.11.
```

```matlab
beta         = 10^(-2);
tic; imresult_tik_2 = p2tikhonov(imblurd, H,beta); t2 = toc;
```

```matlabTextOutput
n = 162180
lsqr converged at iteration 166 to a solution with relative residual 0.011.
lsqr converged at iteration 171 to a solution with relative residual 0.011.
lsqr converged at iteration 166 to a solution with relative residual 0.011.
```

```matlab
% Reconstruction with beta = 10^-3
beta         = 10^(-3);
imresult_tik_3 = p2tikhonov(imblurd, H,beta);
```

```matlabTextOutput
n = 162180
lsqr converged at iteration 998 to a solution with relative residual 0.0012.
lsqr stopped at iteration 1000 without converging to the desired tolerance 0.0001
because the maximum number of iterations was reached.
The iterate returned (number 1000) has relative residual 0.0013.
lsqr converged at iteration 998 to a solution with relative residual 0.0012.
```

```matlab
figure;
subplot(2,2,1);
imshow(im1)
title("Original image")

subplot(2,2,2);
p2image(imresult_tik_1, height,width)
title("\beta = 10^{-1}")

subplot(2,2,3);
p2image(imresult_tik_2, height,width)
title("\beta = 10^{-2}")

subplot(2,2,4);
p2image(imresult_tik_3, height,width)
title("\beta = 10^{-3}")
```

![figure_1.png](./report_media/figure_1.png)

With $\beta =10^{-2}$, the original image is recognizable even though some prints remain from the blurry image. When $\beta$ is superior, the reconstructed image is still blurry. On the contrary, for a lower $\beta$, the method introduces some random noise.

<a id="TMP_66bd"></a>

## 2.3 Landweber iteration

The Landweber iteration is a fixed point iteration of the form:

 $$ V^{(k+1)} =V^{(k)} +\alpha H^T (V^{blur} -HV^{(k)} ) $$ 

For sufficiently small $\alpha V^{(k)} \to V^{(\infty )}$ as $k\to \infty$, where

 $$ H^T HV^{(\infty )} =H^T V^{blur} $$ 

So we recover the same solution generated by the Naive method asymptotically. However, we can effectively regularize the problem by looking at partly converged results.


Let's show that the fixed\-point iteration converges to the solution to the normal equations if $0<\alpha <\frac{2}{\sigma_1^2 }$ where $\sigma_1$ is the largest singular value of $H$ 


Suppose $0<\alpha <\frac{2}{\sigma_1^2 }$ , as $\alpha$ is strictly positive, the sequence of $V_k$ can be written as an arithmetic\-geometric sequence: 

 $$ V_{k+1} =(I-\alpha H^T H)V_k +\alpha H^T V^{blur} $$ 

Define another sequence $U_k$ such that $U_0 =V_0$ and:

 $$ U_{k+1} =V_{k+1} -V_k $$ 

Then $U_k$ is a geometric sequence with the common ratio $(I-\alpha H^T H)$ 

 $$ U_k =(I-\alpha H^T H)^k V_0 \;\textrm{for}\;\textrm{all}\;k $$ 

Then,

 $$ V_{k+1} -V_k =\alpha H^T HV_k +\alpha H^T V^{blur} =(I-\alpha H^T H)^k V_0 $$ 

 $$ \alpha H^T HV_k =(\alpha H^T H-1)^k V_0 +\alpha H^T V^{blur} $$ 

The matrix $(\alpha H^T H-1)^k$ is a diagonal of $(\alpha \sigma_1^2 -1)^k$. As $\alpha <\frac{1}{\sigma_1^2 }$, the matrix tends to the zero matrix when $k$ tends to $\infty$. So $\alpha H^T HV_k$ converges toward $\alpha H^T V^{blur}$ when $k\to \infty$ which is constant $V_k$ is the solution of the following normal equation:

 $$ H^T HV=H^T V^{blur} $$ 


Calculating $\sigma_1^2$ can be expensive, but there is a cheap upper bound:

 $$ \sigma_1^2 \le \|H{\|}_1 \|H{\|}_{\infty } $$ 

Let us prove it using the usual norms:

 $$ \|H{\|}_1 =\textrm{largest}\;l_1 \;\textrm{norm}\;\textrm{of}\;\textrm{the}\;\textrm{columns}\;\textrm{of}\;H $$ 

 $$ \|H{\|}_2 =\textrm{largest}\;\textrm{singular}\;\textrm{value}\;\sigma_1 \;\textrm{of}\;H $$ 

 $$ \|H{\|}_{\infty } =\textrm{largest}\;l_1 \;\textrm{norm}\;\textrm{of}\;\textrm{the}\;\textrm{rows}\;\textrm{of}\;H $$ 

Then $\|H{\|}_{\infty } =\|H^T {\|}_1$. Consider $v$ the first singular vector of $H^T H$ and take the $l_1$ norm of it.

 $$ \|\sigma_1^2 v{\|}_1 =\|H^T Hv{\|}_1 \le \|H^T {\|}_1 \|Hv{\|}_1 \le \|H{\|}_{\infty } \|H{\|}_1 \|v{\|}_1 $$ 

Finally,

 $$ \|H{\|}_2 =\sigma_1^2 \le \|H{\|}_1 \|H{\|}_{\infty } $$ 


Let us now compute the reconstructed image with the Landweber iteration for changing parameters $n$ and $\alpha$ 

```matlab
n=100;

% n = 100, alpha = 0.5
imresult_land_100_05 = p2landweber(imblurd, H, n, 0.5);
% n = 100, alpha = 1
imresult_land_100_1 = p2landweber(imblurd, H, n, 1);
% n = 100, alpha = 1.5
imresult_land_100_15 = p2landweber(imblurd, H, n, 1.5);
% n = 100, alpha = 2
imresult_land_100_2 = p2landweber(imblurd, H, n, 2);

figure;
subplot(2,2,1);
p2image(imresult_land_100_05, height,width)
title("n = 100, \alpha = 0.5")

subplot(2,2,2);
p2image(imresult_land_100_1, height,width)
title("n = 100, \alpha = 1")

subplot(2,2,3);
p2image(imresult_land_100_15, height,width)
title("n = 100, \alpha = 1.5")

subplot(2,2,4);
p2image(imresult_land_100_2, height,width)
title("n = 100, \alpha = 2")
```

![figure_2.png](./report_media/figure_2.png)

We can see a slight difference between the image with $\alpha =0.5$ and the one with $\alpha =2$. A high  value for $\alpha$ seems to improve the results. However, the condition $\alpha <\frac{2}{\sigma_1^2 }$ together with the  proposition "The largest singular value of $H$ is just below one" limit the value of $\alpha$ to 2. For two close values of $\alpha$, the difference in the result can be hard to see. We decide to keep $\alpha =2$ as the best value for $\alpha$ parameter and try to see the effect of the parameter . 

```matlab
alpha = 2;

% n = 10, alpha = 2
imresult_land_10_2 = p2landweber(imblurd, H, 10, alpha);
% n = 1000, alpha = 2
tic; imresult_land_1000_2 = p2landweber(imblurd, H, 1000, alpha); t3 = toc;

figure;
subplot(2,2,1);
imshow(im1)
title("Original image")

subplot(2,2,2);
p2image(imresult_land_10_2, height,width)
title("n = 10, \alpha = 2")

subplot(2,2,3);
p2image(imresult_land_100_2, height,width)
title("n = 100, \alpha = 2")

subplot(2,2,4);
p2image(imresult_land_1000_2, height,width)
title("n = 1000, \alpha = 2")
```

![figure_3.png](./report_media/figure_3.png)

The number of iterations $n$ improves the results as it increases. For $n=100$, the reconstructed image is quite good. The original image is recognizable, and the results are almost equivalent to the best result of Tikhonov method.

<a id="TMP_9531"></a>

# Conclusions
```matlab
figure;
subplot(2,2,1);
imshow(im1)
title("Original image")

subplot(2,2,2);
p2image(imresult_naive, height,width)
title("Naive method")

subplot(2,2,3);
p2image(imresult_tik_2, height,width)
title("Tikhonov regularization")

subplot(2,2,4);
p2image(imresult_land_1000_2, height,width)
title("Landweber iteration")
```

![figure_4.png](./report_media/figure_4.png)

In addition to having similar results to Landweber iteration, the Tikhonov regularization has a lower computation time. In conclusion, it seems to be the best method in our case.

```matlab
% Timing and testing harness the project 
fprintf('Naive:     %g s\n', t1);
```

```matlabTextOutput
Naive:     16.8774 s
```

```matlab
fprintf('Tikhonov:  %g s\n', t2);
```

```matlabTextOutput
Tikhonov:  30.6599 s
```

```matlab
fprintf('Landweber: %g s\n', t3);
```

```matlabTextOutput
Landweber: 297.289 s
```

