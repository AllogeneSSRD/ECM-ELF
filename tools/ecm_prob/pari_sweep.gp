read("friendly_curves.gp");

pari_mont(A,x) = {
  my(B=x*(x^2+A*x+1));
  if(B==0 || A^2==4,return([]));
  [ellinit([0,A*B,0,B^2,0]),[B*x,B^2]];
};

pari_suyama(s) = {
  my(u=s^2-5,v=4*s);
  if(u*v==0,return([]));
  pari_mont((v-u)^3*(3*u+v)/(4*u^3*v)-2,(u/v)^3);
};

pari_curve(f,m,p) = {
  if(f<=2,return(ecmf_model(f,m,p)));
  if(f==3,
    my(H=ellinit([0,-1,0,-120,432],p),R=ellmul(H,[-6,30],m));
    if(#R==1 || R[1]==24,return([]));
    return(pari_suyama(120/(R[1]-24)+5));
  );
  if(f==4,return(pari_suyama(Mod(m,p))));
  if(f==5,return(pari_mont(4*Mod(m,p)/2^32-2,Mod(2,p))));
  error("unknown curve family");
};

pari_nontorsion(f,m) = {
  forprime(p=1009,1103,
    my(C=pari_curve(f,m,p));
    if(#C && ellmul(C[1],C[2],27720)!=[0],return(1));
  );
  0;
};

pari_hits(E,P,n,S,B1,B2) = {
  my(g=gcd(n,S),Q=ellmul(E,P,g),remaining=n/g,F,q);
  if(Q==[0],return([1,1]));
  if(remaining<=B1 || B2<=B1,return([0,0]));
  F=factor(remaining)[,1];
  for(i=1,#F,
    q=F[i];
    if(q>B1 && q<=B2 && ellmul(E,Q,q)==[0],return([0,1]));
  );
  [0,0];
};

pari_scan(families,rosters,primes,bounds,mult,check) = {
  my(scalars=vector(#bounds,i,mult*lcm([1..bounds[i][1]])),p,C,n,r,hit,expected,counts);
  for(j=1,#families,
    for(k=1,#rosters[j],
      if(!pari_nontorsion(families[j],rosters[j][k]),error("no non-torsion witness for seed ",rosters[j][k]));
    );
  );
  for(i=1,#primes,
    p=primes[i];
    if(!isprime(p),error("non-prime sample ",p));
    counts=matrix(#families,#bounds*3);
    for(j=1,#families,
      for(k=1,#rosters[j],
        C=pari_curve(families[j],rosters[j][k],p);
        if(!#C,
          for(b=1,#bounds,counts[j,3*b]++);next();
        );
        n=ellcard(C[1]);
        if(check,r=ellorder(C[1],C[2],[n,factor(n)]));
        for(b=1,#bounds,
          hit=pari_hits(C[1],C[2],n,scalars[b],bounds[b][1],bounds[b][2]);
          if(check,
            expected=r/gcd(r,scalars[b]);
            if(hit!=[expected==1,expected==1 || (expected>bounds[b][1] && expected<=bounds[b][2] && isprime(expected))],error("point order cross-check mismatch"));
          );
          counts[j,3*b-2]+=hit[1];counts[j,3*b-1]+=hit[2];
        );
      );
    );
    print(p,"|",counts);
  );
};
