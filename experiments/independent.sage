from sage.version import version as release
print("SageMath",release)
def outer(K,u,v,w):
    t=vector(K,[K(i)*K(j)*K(k) for i in u for j in v for k in w])
    assert t==matrix(K,[u]).tensor_product(matrix(K,[v])).tensor_product(matrix(K,[w])).row(0)
    return t
for q in (2,3,5,16,251):
    K=GF(q,'b')
    t=outer(K,[1,2],[1,0],[3,1])+outer(K,[0,1],[1,1],[2,4])
    y=vector(K,[t[0],t[7],sum(t)])
    print(q,t,y)
    assert t==vector(K,[3,1,0,0,8,6,2,4]) and y==vector(K,[3,4,24])
P=PolynomialRing(GF(2),'x')
x=P.gen()
L=GF(16,'a',modulus=x^4+x+1)
a=L.gen()
z=outer(L,[a,1],[1/a,1],[1,a])
print(z, sum(z))
assert z==vector(L,[1,a,a,a^2,a^3+1,1,1,a]) and sum(z)==a^3+a^2+a
print('OK')
