\\ Run with tools/ecm_prob as cwd. The caller proves each modulus once.
read("pari_sweep.gp");

ss_model(p, f, s) = {
  my(t,x,a);
  if(f == -1 && p == 5, return([])); \\ Singular AM auxiliary curve.
  if(f == -1, return(pari_curve(2,s,p)));
  if(f == 0, return(pari_curve(4,s,p)));
  if(f == 3, return(pari_curve(5,s,p)));
  if(f == 1, return(pari_mont(4*Mod(s,p)^2/2^64-2,Mod(2,p))));
  if(f != 2, error("unknown Montgomery parameter"));
  t=ellmul(ellinit([0,36],p),[-3,3],s);
  if(#t == 1 || t[2] == 3, return([]));
  x=(3*t[1]+t[2]+6)/(2*(t[2]-3));
  if(x == 0, return([]));
  a=(1-3*x^4-6*x^2)/(4*x^3);
  \\ Rescaling y by 4*a+10 takes this B to the reciprocal B of PARAM2.
  pari_mont(a,Mod(2,p));
};

ss_parts(n) = {
  my(F=factor(n));
  vector(matsize(F)[1],i,[F[i,1],F[i,2]]);
};

ss_lcm(b) = vecprod(apply(q->q^logint(b,q),primes([2,b])));

\\ After multiplying by m*lcm(1..B1), a feasible point is O or has prime
\\ order <= B2. Look for a multiple in 1..B2 without counting the curve.
\\ With D=2w+1 every such integer is gD+j, -w <= j <= w. Equal x means
\\ equality up to sign. Composite orders and overshoot are checked later.
ss_possible(E,P,k,b) = {
  my(Q=ellmul(E,P,k),w,D,H=Map(),R,T);
  if(#Q==1,return(1));
  if(!b,return(0));
  w=sqrtint(b\2)+1; D=2*w+1; R=Q;
  for(j=1,w,
    if(#R==1,return(1));
    mapput(H,lift(R[1]),1);
    R=elladd(E,R,Q);
  );
  T=ellmul(E,Q,D); R=T;
  for(g=1,(b+w)\D,
    if(#R==1 || mapisdefined(H,lift(R[1])),return(1));
    R=elladd(E,R,T);
  );
  0;
};

ss_order(p,f,s,verify=0,k=0,b=0) = {
  my(m=ss_model(p,f,s),E,P,n,F,r);
  if(!#m || #m[2]==1, return([s]));
  E=m[1]; P=m[2];
  if(!ellisoncurve(E,P),error("invalid base point"));
  if(k && !ss_possible(E,P,k,b),return([s,0]));
  n=ellcard(E); F=factor(n);
  r=ellorder(E,P,[n,F]);
  if(verify,
    if(ellmul(E,P,r)!=[0],error("order does not annihilate point"));
    for(i=1,matsize(F)[1],
      if(!isprime(F[i,1]),error("unproven group prime"));
      if(r%F[i,1]==0 && ellmul(E,P,r/F[i,1])==[0],error("nonminimal order"));
    );
  );
  [s,n,r,vector(matsize(F)[1],i,[F[i,1],F[i,2]])];
};
