# Numerical fixture only. Run in SageMathCell using the Sage language.
K = GF(251)
a, b, c = identity_matrix(K, 3).rows()
terms = [(a,a,a), (b,b,b), (c,c,c), (a,b,c)]
t = vector(K, [sum(u[i]*v[j]*w[k] for u,v,w in terms)
               for i in range(3) for j in range(3) for k in range(3)])
A = matrix(K, [[1]*27, [1]+[0]*26])
assert t == vector(K, [int(i in (0,5,13,26)) for i in range(27)])
assert A*t == vector(K, [4,1])
print(A*t)
