# Bayesian Reasoning Playground

Four classification problems solved with Naive Bayes from scratch, in one HTML file that runs in the browser with no libraries or network.

Open `bayesian-reasoning-playground.html`, pick a lab, set the evidence and press **Run** or **Step**.

## Contents

- [What is Bayesian reasoning?](#what-is-bayesian-reasoning)
- [From Bayes' rule to Naive Bayes](#from-bayes-rule-to-naive-bayes)
- [Problem 1: Delivery delay prediction](#problem-1-delivery-delay-prediction)
- [Problem 2: Fruit quality grading](#problem-2-fruit-quality-grading)
- [Problem 3: Machine fault detection](#problem-3-machine-fault-detection)
- [Problem 4: Network access screening](#problem-4-network-access-screening)
- [Using the playground](#using-the-playground)
- [Limitations](#limitations)

## What is Bayesian reasoning?

Bayesian reasoning is a way of updating a belief when new evidence arrives. You start with how likely something is, look at a clue, and revise.

$$P(C \mid x) = \frac{P(C)\,P(x \mid C)}{P(x)}$$

| Term | Name | Question it answers |
|---|---|---|
| $P(C)$ | Prior | How likely is this class before seeing anything? |
| $P(x \mid C)$ | Likelihood | If it were this class, how often would we see this evidence? |
| $P(x)$ | Evidence | How often do we see this evidence overall? |
| $P(C \mid x)$ | Posterior | How likely is this class now that we have seen it? |

For example, 10 of the 24 training routes were late, so the prior for "late" is 42%. Heavy traffic is far more common on late routes than on punctual ones, so seeing it raises that belief sharply.

## From Bayes' rule to Naive Bayes

Each problem has several clues. Naive Bayes assumes they are **independent once the class is known**, so their likelihoods can be multiplied:

$$P(C \mid x_1,\dots,x_n) \propto P(C)\prod_{j=1}^{n} P(x_j \mid C)$$

The assumption is "naive" because real clues are often related. The classifier can still rank the classes well.

### The steps

1. **Prior:** count the share of each class in the training data.
2. **Likelihoods:** for each class, count how often each feature value appears.
3. **Smoothing:** add $\alpha$ to every count.

$$P(X_j=v \mid C=c) = \frac{N_{j,v,c}+\alpha}{N_c+\alpha K_j}$$

   Here $N_{j,v,c}$ counts the rows of class $c$ with value $v$, $N_c$ counts all rows of class $c$, and $K_j$ is the number of values the feature can take.

4. **Log-score:** add logarithms, which avoids multiplying many small numbers.

$$L(c) = \log P(c) + \sum_j \log P(x_j \mid c)$$

5. **Normalise:** turn the two scores into probabilities that add to 100%.

$$P(c \mid x) = \frac{e^{L(c)}}{\sum_{c'} e^{L(c')}}$$

6. **Decide:** pick the class with the larger probability.

### Why smoothing matters

No on-time route in the training data had high traffic. Without smoothing, that likelihood is 0, which rules out "on time" whatever the other clues say. With $\alpha = 1$ it becomes $(0+1)/(14+3) = 0.059$: unlikely, but possible.

## The four problems

All four use 24 training rows and 8 test rows, with $\alpha = 1$.

| Problem | Classes | Features | Training split |
|---|---|---|---|
| Delivery delay | late / on_time | 6 categorical | 10 / 14 |
| Fruit grading | grade_a / grade_b | 5 categorical | 12 / 12 |
| Machine fault | fault / normal | 6 binary | 12 / 12 |
| Network access | intrusion / legitimate | 6 binary | 12 / 12 |

## Problem 1: Delivery delay prediction

**Question:** will this route arrive late?

| Feature | Values |
|---|---|
| `weather` | clear, fog, rain |
| `traffic` | low, medium, high |
| `distance_band` | short, medium, long |
| `vehicle_type` | bike, van, truck |
| `service_level` | regular, express |
| `day_type` | weekday, weekend |

**Model storage:** a long-form table with one row per class, attribute and category.

### Worked example (test record T1)

Route: rain, high traffic, long distance, truck, regular, weekday.

| Factor | Late | On time |
|---|---|---|
| Prior | 10/24 = 0.417 | 14/24 = 0.583 |
| weather = rain | 0.462 | 0.235 |
| traffic = high | 0.462 | 0.059 |
| distance = long | 0.615 | 0.118 |
| vehicle = truck | 0.308 | 0.353 |
| service = regular | 0.583 | 0.500 |
| day = weekday | 0.583 | 0.563 |
| **Product** | **0.00572** | **0.0000943** |
| **Log-score** | **−5.164** | **−9.269** |

$$P(\text{late} \mid x) = \frac{0.00572}{0.00572 + 0.0000943} = 98.4\%$$

**What drives it:** traffic and distance. Vehicle, service level and day barely move the result.

## Problem 2: Fruit quality grading

**Question:** is this sample Grade A or Grade B?

| Feature | Values | Typical of Grade A | Typical of Grade B |
|---|---|---|---|
| `skin_color` | green, yellow, golden | golden | green |
| `firmness` | soft, medium, firm | firm | soft |
| `size_group` | small, medium, large | large | small |
| `blemish_level` | none, few, many | none | many |
| `sugar_level` | low, medium, high | high | low |

**Model storage:** a nested dictionary, `tree[grade][property][value]`.

**Example (T1):** golden, firm, large, no blemishes, high sugar. The scores are −3.868 for Grade A and −11.748 for Grade B, so P(Grade A) is above 99.9%.

**What to notice:** some values carry no information. "Few blemishes" has likelihood 0.400 in both grades, so its ratio is 1 and the belief does not move.

## Problem 3: Machine fault detection

**Question:** is the machine faulty?

Every feature is 1 (present) or 0 (absent).

| Feature | P(present \| fault) | P(present \| normal) | Ratio |
|---|---|---|---|
| `high_temperature` | 0.643 | 0.286 | 2.25 |
| `strong_vibration` | 0.643 | 0.286 | 2.25 |
| `low_pressure` | 0.571 | 0.214 | 2.67 |
| `low_oil_level` | 0.571 | 0.286 | 2.00 |
| `warning_light_on` | 0.714 | 0.286 | 2.50 |
| `unusual_noise` | 0.643 | 0.214 | 3.00 |

**Model storage:** a table of classes by (feature, value) pairs.

**What to notice:** an absent symptom is evidence too. With all six absent (T5), P(fault) falls to 1.5%.

**Closest call:** T4 (high temperature, strong vibration and unusual noise, warning light off) is a fault at 66.5%.

## Problem 4: Network access screening

**Question:** is this access an intrusion?

| Signal | P(present \| intrusion) | P(present \| legitimate) | Ratio |
|---|---|---|---|
| `failed_logins` | 0.643 | 0.214 | 3.00 |
| `unusual_port` | 0.714 | 0.214 | 3.33 |
| `large_transfer` | 0.643 | 0.286 | 2.25 |
| `new_device` | 0.571 | 0.357 | 1.60 |
| `encrypted_payload` | 0.786 | 0.143 | 5.50 |
| `off_hours` | 0.714 | 0.286 | 2.50 |

**Model storage:** only $\theta_{j,c} = P(X_j = 1 \mid C = c)$. An absent signal uses $1 - \theta_{j,c}$:

$$L(c) = \log P(c) + \sum_j \big[x_j \log \theta_{j,c} + (1 - x_j)\log(1 - \theta_{j,c})\big]$$

**What to notice:** an uninspectable payload is the strongest single signal, and a new device is the weakest.

**Results:** all 8 test records are classified correctly. The false-alarm rate is $FP / (FP + TN) = 0\%$.

## Using the playground

| Control | What it does |
|---|---|
| **T1 to T8** | Loads a test record |
| **Evidence** | Changes a feature value; untick *use* to ignore it |
| **Smoothing α** | Changes the Laplace smoothing |
| **Prior** | Overrides the learned prior |
| **Decision threshold** | Sets the probability needed to call the first class (late, Grade A, fault, intrusion) |
| **Training data** tab | Flip labels or remove rows and the model relearns |
| **Test audit** tab | Shows all 8 test predictions and the confusion matrix |

The confusion matrix shows actual classes as rows and predicted classes as columns.

## Things to try

1. In the delivery lab, set α to 0 and choose high traffic. What happens to P(late)?
2. Move the prior to 5%. How many clues does it take to reach a positive decision?
3. Lower the decision threshold in the network lab. When do false alarms start?
4. Flip two training labels and see which test predictions change.

## Limitations

- Eight test records are too few to judge real performance. 100% accuracy here does not mean the model would be perfect on new data.
- The datasets are small teaching examples.
- Related clues get counted twice under the independence assumption, which can make probabilities too extreme.
