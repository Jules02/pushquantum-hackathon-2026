# Overview

## Optimizer comparison:

| Instance | Classical SA (Baseline) | Little MC (3L) | Double MC (3L) | Double MC (5L) | LBFGS (10 iter, 3L) | LBFGS (20 iter, 3L) | QNSPSA (default, maxiter=15, 3L) | QNSPSA (blocking=True, maxiter=30, 3L) | QNSPSA (blocking=False, maxiter=30, 3L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `po_a200_t10_orig_b050_l1e-4` (28) | -1,029,109 | **-700,651 (+31.92%)** | -697,339 (+32.24%) | -679,889 (+33.93%) | -680,917 (+33.83%) | -691,827 (+32.77%) | -686,241 (+33.32%) | -691,226 (+32.83%) | -699,138 (+32.06%) |
| `po_a200_t10_s00_b050_l1e-4` (29) | -1,074,982 | -792,386 (+26.29%) | -789,019 (+26.60%) | **-792,557 (+26.27%)** | -785,235 (+26.95%) | -783,170 (+27.15%) | -790,673 (+26.45%) | -786,296 (+26.85%) | -786,152 (+26.87%) |
| `po_a200_t15_s01_b050_l1e-4` (34) | -1,505,429 | -1,118,305 (+25.72%) | -1,086,779 (+27.81%) | -816,873 (+45.74%) | -1,143,647 (+24.03%) | -1,112,529 (+26.10%) | **-1,144,958 (+23.94%)** | -1,116,042 (+25.87%) | -1,142,738 (+24.09%) |
| `po_a200_t15_s02_b050_l1e-4` (35) | -1,496,146 | -1,161,465 (+22.37%) | **-1,174,712 (+21.48%)** | -929,537 (+37.87%) | -1,170,291 (+21.78%) | -1,170,488 (+21.77%) | -1,172,891 (+21.61%) | -1,160,357 (+22.44%) | -1,168,349 (+21.91%) |



### Solver4.py monte carlo results

The main results are summarized inn this table, the rest in this section is just data.

| Instance | Little Monte Carlo; 3 Layers | Double Monte Carlo; 3 Layers | Double Monte Carlo; 5 Layers |
| :--- | :---: | :---: | :---: |
| `po_a200_t10_orig_b050_l1e-4` (28) | **-700,651** | -697,339 | -679,889 |
| `po_a200_t10_s00_b050_l1e-4` (29) | -792,386 | -789,019 | **-792,557** |
| `po_a200_t15_s01_b050_l1e-4` (34) | **-1,118,305** | -1,086,779 | -816,873 |
| `po_a200_t15_s02_b050_l1e-4` (35) | -1,161,465 | **-1,174,712** | -929,537 |

### LBFGS optimizer

On n-layers : 3

| Instance | 10 Iterations | 20 Iterations | QNSPSA default params(see also next section)
| :--- | :---: | :---: | :----: |
| `po_a200_t10_orig_b050_l1e-4 (28)` | -680917 | **-691827** | -686241 |
| `po_a200_t10_s00_b050_l1e-4 (29)` | -785235 | -783170 | **-790673** |
| `po_a200_t15_s01_b050_l1e-4 (34)` | -1143647 | -1112529 | **-1144958** |
| `po_a200_t15_s02_b050_l1e-4 (35)` | -1170291 | -1170488 | **-1172891** |

On n-layers: 5

- po_a200_t10_orig_b050_l1e-4 (28) | score=-679197

- po_a200_t10_s00_b050_l1e-4.sol (29) | score=-772759

With this, I didn't do the other 2, since n-layers = 5 does not seem to be adding much.

### QNSPSA optimizer 



| Instance | QNSPSA (default [so maxiter = 15], 3 layers) | QNSPSA (blocking=True, max_iter=30, 3 layers) | QNSPSA (blocking=False, max_iter=30, 3 layers) |
| :--- | :---: | :---: | :---: |
| `po_a200_t10_orig_b050_l1e-4 (28)` | -686241 | -691226 | **-699138** |
| `po_a200_t10_s00_b050_l1e-4 (29)` | **-790673** | -786296 | -786152 |
| `po_a200_t15_s01_b050_l1e-4 (34)` | **-1144958** | -1116042 | -1142738 |
| `po_a200_t15_s02_b050_l1e-4 (35)` | **-1172891** | -1160357 | -1168349 |




# These are solver4.py results:

Instances: 28, 29, 34, 35

Lambda : 1e-4
n_layers = 3

"--assets 200 --days 15 --lambda 1e-4 --budget 50 --cloud false --approach A --encoding dense --mc-iterations 10 --mc-population 500 --n-layers 3"

------

Instance : po_a200_t10_s00_b050_l1e-4 (29)
"A-dense-s1": -792386


-------


Instance : po_a200_t10_orig_b050_l1e-4 (28)
"A-dense-s1": -700651

----------

Instance : po_a200_t15_s01_b050_l1e-4 (34)
"A-dense-s1": -1118305

-------


Instance: po_a200_t15_s02_b050_l1e-4 (35)
"A-dense-s1": -1161465


## With longer iterations:

mc-iterations: 20 

mc-population: 1000

n-layers: 3

------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -697339

-------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -789019

--------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -1086779

--------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -1174712


--------------

## With higher iterations and n-layers:

mc-iterations: 20 

mc-population: 1000

n-layers: 5

-----------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -679889

------------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -792557

------------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -816873


------------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -929537

## With l_bfgs_b (max_iterations: 10; 3 layers):

optimizer: l_bfgs_b

max-iterations: 10

n-layers: 3

------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -680917

-------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -785235

--------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -1143647

--------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -1170291

--------------

## With l_bfgs_b (max_iterations: 20; 3 layers):

optimizer: l_bfgs_b

max-iterations: 20

n-layers: 3

------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -691827

-------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -783170

--------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -1112529

--------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -1170488




## With QNSPSA (default parameters; 3 layers):

optimizer: QNSPSA

parameters: default

n-layers: 3

Run log: AutoData/manual_1634/manual_1653.json

------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -686241

-------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -790673

--------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -1144958

--------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -1172891

--------------



## With QNSPSA (blocking: True; max_iterations: 30; 3 layers):

optimizer: QNSPSA

qnspsa-blocking: True

max-iterations: 30

n-layers: 3

------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -691226

-------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -786296

--------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -1116042

--------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -1160357

--------------

## With QNSPSA (blocking: False; max_iterations: 30; 3 layers):

optimizer: QNSPSA

qnspsa-blocking: False

max-iterations: 30

n-layers: 3

------------

Instance : po_a200_t10_orig_b050_l1e-4 (28)

"A-dense-s1": -699138

-------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)

"A-dense-s1": -786152

--------------

Instance : po_a200_t15_s01_b050_l1e-4 (34)

"A-dense-s1": -1142738

--------------

Instance : po_a200_t15_s02_b050_l1e-4 (35)

"A-dense-s1": -1168349

--------------










# Solver3.py results

Instances: 28, 29, 34, 35

Lambda : 1e-4
n_layers : 3


-------------

Instance: po_a200_t10_orig_b050_l1e-4 (28)
"A-dense-s1" : -1,031,187


--------------

Instance : po_a200_t10_s00_b050_l1e-4 (29)
"A-dense-s1": -1,075,739


---------------

Instance: po_a200_t15_s01_b050_l1e-4 (34)
"A-dense-s1": -1,505,275


---------------

Instance: po_a200_t15_s02_b050_l1e-4 (35)
"A-dense-s1": -1,496,000 (circa)




# SA results:

Instance | Objective 

28: -1029109,

29: -1074982,

34: -1505429,

35: -1496146,
