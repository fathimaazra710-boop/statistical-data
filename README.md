NumPy and SciPy

NumPy and SciPy are very important Python libraries used in Data Science, Machine Learning, and Scientific Computing. NumPy is a Python library used to perform fast mathematical and numerical operations on large amounts of data. Instead of using normal Python lists, NumPy uses arrays, which are much faster and more efficient. SciPy built on top of NumPy, meaning it uses NumPy arrays but adds many advanced scientific and statistical tools.


Introduction to statistics for data science


Statistics helps us collect, analyze, understand, and make decisions from data. In Data Science, statistics is used to find patterns, make predictions, and draw conclusions from data.
Descriptive statistics summarize and describe data. Descriptive statistics include mean, median, mode, standard deviation , etc...

Mean:-
The mean is the average value of a dataset .We use mean() function . 
	Formula
		Mean= Number of values / Sum of all values
	​
Median:-
The median is the middle value when data is arranged in order. We use median() function. 

Mode:-
The mode is the value that appears most frequently. We use mode() function .

Standard Deviation:-
Standard deviation measures how spread out data is from the mean. (Low SD → Consistent sales , High SD → Unpredictable sales ). We use std() function to calculate standard deviation.

Probability Distributions

A probability distribution shows how values are distributed.

1.Normal Distribution

Most common distribution.
Characteristics:
	Bell-shaped curve
	Symmetrical
	Mean = Median = Mode

2.Uniform Distribution

Every value has equal probability.

3.Binomial Distribution

Used when there are only two outcomes:
Success/Failure
Yes/No
Win/Lose

Hypothesis Testing( t- Test , p-value)

Used to check whether a claim is true using sample data.
e.g.
	before = [100,110,120,115,105]
	after = [130,135,140,145,150]

	t_stat, p_value = stats.ttest_ind(before, after)

	print("T-Statistic:", t_stat)
	print("P-Value:", p_value)

p-value

A p-value tells us whether a result happened by chance.
p-value < 0.05 :- Result is statistically significant.
p-value > 0.05 :- Result is not statistically significant.

Correlation and Covariance

These measure relationships between variables.

Correlation:-
Shows strength and direction of relationship. Correlation is calculated using corr() method.
Range:
−1≤r≤1

Positive Correlation:- As one variable increases, the other increases.
Negative Correlation:- As one variable increases, the other decreases.
No Correlation:- No relationship.

e.g.
	data = pd.DataFrame({
    		'Advertising': [10,20,30,40,50],
    		'Sales': [100,200,300,400,500]
	})

	corr = data['Advertising'].corr(data['Sales'])
	print("Correlation:", corr)
	# print the correlation matrix
	print(data.corr( ))

Covariance:- 
Covariance tells whether variables move together. Covariance is calculated using cov() method.
Positive Covariance :- Both increase together.
Negative Covariance :- One increases while the other decreases.

e.g.
	cov = data['Advertising'].cov(data['Sales'])
	print("Covariance:", cov)

Confidence Intervals (CI)

A confidence interval gives a range where the true value is likely to lie.

Margin of Error

Margin of Error tells how much the estimate may differ from the true value.

Formula
Confidence Interval=Estimate ± Margin of Error







