\\ Research only. Run from tools/ecm_prob. p is the Mersenne exponent.
read("curve_research.gp");

mt_aux(d) = ellinit([0,2*d,0,-3*d^2,0]);

mt_A(u) = -2-64*u^3/((u-1)^3*(3*u+1));
mt_H(u) = (1-u)*(3*u+1);

mt_hit(E,P,B1,B2) = {
  my(n=ellcard(E),r=ellorder(E,P,[n,factor(n)]),z=r/gcd(r,48),F=factor(z),l);
  for(i=1,matsize(F)[1],l=F[i,1];z/=l^min(F[i,2],logint(B1,l)));
  [n,r,if(z==1,2,if(z>B1 && z<=B2 && isprime(z),1,0))];
};

\\ Fixed parameter panel. Sample a fresh 45-bit prime per exponent,
\\ odd multiplier and residue. Never substitute a different sigma on failure.
mt_panel(p,z,reps,start=0) = {
  my(d=kronecker(-1,p)*p,P=mt_seed(d,z),U,Q,u,A,H,B,F,G,n,sign,am,hit,base,q,idx,res);
  my(lo=2^44,step=24*p,offset,left,right,seen=Map());
  my(matched);
  setrand(20261213+p+if(start,1000000,0));
  for(i=1,32,
    idx=if(start,1,2*i-1);
    for(j=1,4,
      res=[1,7,17,23][j];offset=lift(chinese(Mod(1,p),Mod(res,24)));
      left=(lo-offset+step-1)\step;right=(2*lo-1-offset)\step;
      for(k=1,reps,
        until(!mapisdefined(seen,q) && isprime(q),q=offset+step*(left+random(right-left+1)));
        mapput(seen,q,1);
        U=ellinit(mt_aux(d)[1..5],q);Q=ellmul(U,P,idx);u=Q[1]/(3*d);
        A=mt_A(u);H=mt_H(u);B=2*(5+2*A);
        G=ellinit([0,A*B,0,B^2,0]);sign=kronecker(lift(B/H),q);
        hit=mt_hit(G,[2*B,B^2],4096,409600);
        n=if(sign==1,hit[1],2*(q+1)-hit[1]);if(n%24,error("lost 24"));
        am=ecmf_model(2,if(start,10000000+p*4096,10000+p*256)+#seen,q);
        base=mt_hit(am[1],am[2],4096,409600);
        if(start,
          B=start*(start^2+A*start+1);
          if(kronecker(lift(B/H),q)!=1,error("start landed on twist"));
          matched=mt_hit(ellinit([0,A*B,0,B^2,0]),[start*B,B^2],4096,409600);
          if(matched[1]!=n,error("wrong matched order"));
        );
        print(p,",",q,",",idx,",",sign,",",hit[1],",",hit[2],",",hit[3],",",base[1],",",base[2],",",base[3],if(start,Str(",",matched[2],",",matched[3]),""));
      );
    );
  );
};

mt_symbolic() = {
  my(z='z,t=(z+1)/2,E=cr_tate(t),r=ellmul(E,[0,0],6)[1],h=ellmul(E,[0,0],3)[1]-r);
  my(A=mt_A(z^2),D=E.disc*(t-1)^36,c=E.c4*(t-1)^12);
  if(A!=(3*r+E.b2/4)/h || h!=mt_H(z^2)*((z+1)/(2*(z-1)^2))^2,error("wrong model"));
  if(mt_A((z+1)/(3*z-1))!=-mt_A(z),error("missed symmetry"));
  if(E.j!=256*(A^2-3)^3/(A^2-4),error("bad j"));
  if(poldegree(D)!=46 || poldegree(c)!=16 || poldegree(gcd(D,c))!=0,error("fibres"));
  print("minimal affine discriminant factors=",factor(D)," c4 degree=",poldegree(c));
};

\\ Given a seed, prove the rational multiples are eligible, independently
\\ of the modular ladder. Keep only small indices in exact arithmetic.
mt_exact(p,z,count) = {
  my(d=kronecker(-1,p)*p,E=mt_aux(d),P=mt_seed(d,z),V=Map(),Q,u,b,F,A);
  for(i=1,count,
    Q=ellmul(E,P,2*i-1);u=Q[1]/(3*d);
    if(!issquare(u,&b) || !issquare(d*(u+1)*(3*u-1)),error("lost square class"));
    F=cr_tate((1+b)/2);A=mt_A(u);
    if(F.j!=256*(A^2-3)^3/(A^2-4) || !issquare(F.disc/d),error("bad Tate multiple"));
    if(mapisdefined(V,F.j),error("repeated j within seed"));
    mapput(V,F.j,1);
    print("exact|",p,"|",z,"|",2*i-1,"|",u,"|",A);
  );
};

\\ Independently compare the matched curve and the X=2 Kummer point.
\\ For a random X the quadratic twist is not selectable modulo a composite.
mt_real(p,z,q,count) = {
  my(d=kronecker(-1,p)*p,E,P,Q,u,A,H,B,F,G,n,m,sign,r,Ft,b);
  if(!isprime(q) || Mod(2,q)^p!=1,error("not a Mersenne prime divisor"));
  E=ellinit(mt_aux(d)[1..5],q);P=mt_seed(d,z);
  for(i=1,count,
    Q=ellmul(E,P,2*i-1);
    if(#Q==1,print("bad|",p,"|",z,"|",q,"|",2*i-1,"|infinity");next);
    u=Q[1]/(3*d);
    if(u*(u^2-1)*(9*u^2-1)==0,print("bad|",p,"|",z,"|",q,"|",2*i-1,"|singular");next);
    A=mt_A(u);H=mt_H(u);B=2*(5+2*A);
    F=ellinit([0,A*H,0,H^2,0]);
    if(!issquare(u,&b),error("lost square root"));
    Ft=cr_tate((1+b)/2);
    n=ellcard(F);
    if(n%24 || ellcard(Ft)!=n || Ft.j!=F.j,error("matched order"));
    if(!B,print("bad|",p,"|",z,"|",q,"|",2*i-1,"|point");next);
    G=ellinit([0,A*B,0,B^2,0]);sign=kronecker(lift(B/H),q);m=ellcard(G);
    if(m!=if(sign==1,n,2*(q+1)-n) || (q%24==23 && m%24),error("twist order"));
    r=ellorder(G,[2*B,B^2],[m,factor(m)]);
    print("real|",p,"|",z,"|",q,"|",2*i-1,"|",lift(A),"|",n,"|",sign,"|",m,"|",r);
  );
};

mt_seed(d,z) = {
  my(w,E=mt_aux(d),P);
  if(z<=0 || !issquare(d*(z^2+1)*(3*z^2-1),&w),error("invalid seed"));
  P=[3*d*z^2,3*d*z*w];
  if(!ellisoncurve(E,P) || ellorder(E,P)!=0,error("torsion seed"));
  P;
};

\\ Covering map to the 2-isogenous cubic. Try all mod-2 combinations
\\ of known independent points, including translates by the full rational E[2].
mt_candidates(p,height,effort) = {
  my(d=kronecker(-1,p)*p,E=mt_aux(d),T=[[0],[0,0],[d,0],[-3*d,0]],L,R,S,z,V=Map(),Q);
  if(p%8!=1 && p%24!=23,return());
  Q=hyperellratpoints(d*(x^2+1)*(3*x^2-1),height);
  for(i=1,#Q,mapput(V,abs(Q[i][1]),"quartic"));
  forstep(e=0,effort,max(1,effort),
    setrand(1);L=ellrank(E,e);
    for(m=1,2^#L[4]-1,
      R=[0];
      for(i=1,#L[4],if(bittest(m,i-1),R=elladd(E,R,L[4][i])));
      for(i=1,4,
        S=elladd(E,R,T[i]);
        if(#S==2 && issquare(S[1]/(3*d),&z) && !mapisdefined(V,abs(z)),
          mapput(V,abs(z),Str("rank",e)));
      );
    );
    if(L[2]==#L[4],break);
  );
  print("aux|",p,"|",L[1],"|",L[2],"|",#L[4],"|",#V);
  for(i=1,#V,
    z=Vec(V)[i];mt_seed(d,z);
    print("seed|",p,"|",z,"|",mapget(V,z));
  );
};

\\ Direct formulas on the original rational curve, no quadratic extension.
mt_mont(E,P) = {
  my(T=[0,0],r=ellmul(E,T,6)[1],h=ellmul(E,T,3)[1]-r);
  [(3*r+E.b2/4)/h,(P[1]-r)/h];
};

mt_find(p,z,effort) = {
  my(d=kronecker(-1,p)*p,E=cr_tate((1+z)/2),F,ch,L,P,M,N=2^p-1);
  mt_seed(d,z);
  if(!issquare(E.disc/d) || ellorder(E,[0,0])!=12,error("bad C12"));
  setrand(1);F=ellminimalmodel(E,&ch);L=ellrank(F,effort);
  print("rank|",p,"|",z,"|",effort,"|",L[1],"|",L[2]);
  if(!#L[4],return());
  P=ellchangepointinv(L[4][1],ch);
  if(!ellisoncurve(E,P) || ellorder(E,P)!=0,error("not an infinite point"));
  M=mt_mont(E,P);
  if(gcd(N,numerator(E.disc)*denominator(E.disc)*denominator(P[1])*denominator(P[2])*denominator(M[1])*denominator(M[2])*numerator((M[1]^2-4)*M[2]*(M[2]^2+M[1]*M[2]+1)))!=1,error("bad reduction"));
  print("start|",p,"|",z,"|",P,"|",M[1],"|",M[2]);
};

\\ Test small points on 2-covers of isogenous models. Map back by the
\\ dual isogeny before using the original Tate curve or computing a bound.
mt_cover(p,z,height) = {
  my(E=cr_tate((1+z)/2),ch,F=ellminimalmodel(E,&ch),S=ellisomat(F));
  my(G,v,C,L,P,M,cnt=0);
  for(i=1,#S[1],
    setrand(1);G=ellminimalmodel(ellinit(S[1][i][1]),&v);
    C=ell2cover(G);
    for(j=1,#C,
      cnt++;L=hyperellratpoints(C[j][1],height);
      for(k=1,#L,
        if(L[k][2]<=0,next);
        P=substvec(C[j][2],[x,y],L[k]);
        if(!ellisoncurve(G,P),error("bad cover image"));
        if(ellorder(G,P),next);
        P=ellchangepointinv(ellisogenyapply(S[1][i][3],ellchangepointinv(P,v)),ch);
        if(!ellisoncurve(E,P) || ellorder(E,P)!=0,error("bad dual image"));
        M=mt_mont(E,P);
        print("cover|",p,"|",z,"|",i,"|",j,"|",L[k]);
        print("start|",p,"|",z,"|",P,"|",M[1],"|",M[2]);return();
      );
    );
  );
  print("miss|",p,"|",z,"|",cnt);
};
