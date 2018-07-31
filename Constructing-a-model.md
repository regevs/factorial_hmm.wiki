This page details how to create your own models.

## Constructor, fields and parameters to the model
You do not need to implement the constructor. Its signature is:
```python
def __init__(self, params, n_steps, calculate_on_init=True):
```
where:
* `params` - this is an object saved as `self.params` but is not used internally. This is convenient when implementing your own methods.
* `n_steps` - the number of steps (e.g., the number of observations)
* `calculate_on_init` - set to False if you want to perform the model building explicitly yourself. (You probably don't.)

In addition, you need to name and define the hidden Markov chains and their size. This is done, by adding a line like this to the class definition:

```python
class MyFactorialHMM(...):
    hidden_indices = I = Indices([['bit', 2], ['trit', 3], ['quit', 4]])
```

This defines three Markov chains: with 2, 3 and 4 states, respectively. The `Indices` class assigns sequential indices to the fields by order of appearance, so that later in the code, they can be referred to as, e.g. `self.I.trit`.

## Methods to implement in all models

The following are methods needed to be implemented, both with discrete and in general observations:

### Setting the transition matrix

The signature is 
```python
SetTransitionMatricesTensor(self):
```
This method calculates and saves the transition matrices of all the hidden Markov chains, per step. This is done by repeated calling to `SetTransitionSubmatrix(self, n_step, field, submatrix)`, where the matrix `submatrix` will be set to be the transition between the `n_step` and `n_step+1` steps of the Markov chains corresponding to `field`. It is highly recommended to use the named value for the field, e.g. `I.bit` (see above). Note that in `submatrix`, element (i,j) (i.e., row i, column j) is the transition probability from state j to state i. The sum of each column must be 1.

An example:
```python
def SetTransitionMatricesTensor(self):
    I = self.I
    p1 = self.params['p1']
    p2 = self.params['p2']

    for n in range(self.n_steps - 1):
        self.SetTransitionSubmatrix(n, I.bit, [[1-p1, p1], [p1, 1-p1]])
        self.SetTransitionSubmatrix(n, I.trit, [[1-p1, p1*(1-p2), 1/3], [p1*p2, 1-p1 ,1/3], [p1*(1-p2), p1*p2, 1/3]])
        self.SetTransitionSubmatrix(n, I.quit, np.identity(4))
```
### Setting the initial hidden state
This sets the probability distribution of the initial state in each of the Markov chain. This is done by repeated calling to `SetInitialHiddenSubstate`, whose signature is `SetInitialHiddenSubstate(self, field, substate)`. This sets the field `field` to the distribution vector defined by `substate. For example:

```python
def SetInitialHiddenState(self):
    I = self.I

    self.SetInitialHiddenSubstate(I.bit, [0.8, 0.2])
    self.SetInitialHiddenSubstate(I.trit, [0.2, 0.4, 0.4])
    self.SetInitialHiddenSubstate(I.quit, [0.25, 0.25, 0.25, 0.25])
```

## Additional methods to implement for discrete observations

For discrete observations, use the `FactorialHMMDiscreteObserved` class. You need to implement the following.

### Observed fields
The model supports an observation composed of several discrete-state fields, each of a possibly different size. This is initialize similarly to the hidden states (preferably after them), e.g
```python
class MyFactorialHMM(FactorialHMMDiscreteObserved):
    hidden_indices = I = Indices([['bit', 2], ['trit', 3], ['quit', 4]])
    observed_indices = J = Indices([['bit_a', 2], ['bit_b', 2], ['digit', 10]])
```

### The distribution of the observed state conditional on the hidden state
The missing ingredient is specifying the distribution of the observed state conditional on the hidden state. This no longer decomposes to different chains. This is done by repeated calls to `SetObservedGivenHiddenSubmatrix`, with signature `SetObservedGivenHiddenSubmatrix(self, n_step, obs_given_hidden)`. Here, `n_step` is the step for this distribution (that is, the model supports nonhomogenous conditional distributions), and `obs_given_hidden` is a multivariate array, defined as follows. The first indices correspond to the observed substates, and then indices correspond to the hidden substates. For example, the entry `obs_given_hidden[o1, o2, o3, h1, h2, h3]` corresponds to the probability `Pr(o1, o2, o3 | h1, h2, h3)`. The full construction, for example, can be:

```python
def SetObservedGivenHidden(self):
    obs_given_hidden = np.ones(self.observed_indices.field_sizes + self.hidden_indices.field_sizes)

    random_state = np.random.RandomState(0)
    for st in self.all_hidden_states:
        R = random_state.rand(*self.observed_indices.field_sizes)
        R /= R.sum()
        obs_given_hidden[[Ellipsis] + list(st)] = R

    for n_step in range(self.n_steps):
        self.SetObservedGivenHiddenSubmatrix(n_step, obs_given_hidden)
```
This creates a random distribution matrix, and also fixes the same matrix for each step, but this is a good template for the code.

## Additional methods to implement for general observations

For general (not necessarily discrete) observations, use the `FactorialHMMGeneralObserved` class. You need to implement the following.

### Observed field(s)
Define the observed fields in addition to the hidden fields, e.g.:
```python
class GaussianFactorialHMM(FactorialHMMGeneralObserved):
    hidden_indices = I = Indices([['bit_a', 2], ['bit_b', 2]])
    observed_indices = J = ['x1','x2']
```
In the following, we focus on an example where the emission probabilities are Normal. For a hidden state `(h1,h2)` `(h1=1,2, h2=1,2)`, and for observe state `j` `(j=1,2)`, the observation is drawn from a Normal distribution with unit variance and mean `mu(h1,h2,j)+m`, where `mu(h1,h2,j)` will be drawn at random during initiation, and `m` is a parameter.

### Constructor
In case you need to override the constructor to perform some initialization, this could be done, e.g.:
```python
def __init__(self, params, n_steps, calculate_on_init=True):
    # Call base class constructor
    super().__init__(params, n_steps, calculate_on_init)
    m = self.params['m']
    # Draw means: one mean for each combination of hidden state and observation. Assume variance=1
    self.mus = m + np.random.RandomState().rand(*(self.hidden_indices.field_sizes + [self.n_observed_states]))
```

### The distribution of the observed state conditional on the hidden state
In the general case, we cannot precalculate the conditional distribution. Therefore, we supply a function that given an observation `z`, calculates the conditional probability for each possible hidden state. More explicitly, 
implement the method:
```python
def GetObservedGivenHidden(self, observed_state):
```
to return a multidimensional array `a` such that, `a[h1, h2, h3]` is the probability `P(z | h1, h2, h3)`.
 
Such an array can be initialized as `a = np.zeros(self.hidden_indices.field_sizes)`.

### Drawing an observation
Finally, we need to explicitly specify how to draw an observation given a hidden state. This is done by implementing `DrawObservedGivenHidden(self, hidden_state, random_state)`, where `hidden_state` specifies the hidden state and `random_state` is a `np.random.RandomState` instance to be used for random draws to provide reproducibility. The function returns the drawn observed state. Example:
```python
def DrawObservedGivenHidden(self, hidden_state, random_state):
    return scipy.stats.norm(loc=self.mus[tuple(hidden_state)]).rvs(size=1, random_state=random_state)
```
