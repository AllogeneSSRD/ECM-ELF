\\ Run from tools/ecm_prob with gp -fq. See curve_research.py for the panels.
read("friendly_curves.gp");

cr_tate(t) = {
  my(c=(3*t^2-3*t+1)*(t-2*t^2)/(t-1)^3,b=c*(2*t-2*t^2-1)/(t-1));
  ellinit([1-c,-b,-b,0,0]);
};

\\ Rational points found on minimal models and mapped back to the Tate equation.
cr_twelve(p) = {
  if(p==6361,return([cr_tate(60/49),[5069502976980/760640573,2302235996919204730800/22274089671188663]]));
  if(p==7369,return([cr_tate(85/73),[158609519096039434482974452345/25434219881723168636238513924,589639110969323955429827361508087741861700435575/584103924676369271175508318044286259624596608]]));
  if(p==18313,return([cr_tate(77/41),[-736832223952825/2562310921284,64046299841577106178125/7291639933403674752]]));
  error("no start point for exponent ",p);
};

\\ Shinde section 24.5: twisted Edwards to Y^2=X^3+AB X^2+B^2 X.
cr_x192_model(t) = {
  my(d=-(t^2+4)^4/(64*(t^2-4)^2*t^2),A=2*(1-d)/(1+d),B=-4/(1+d));
  ellinit([0,A*B,0,B^2,0]);
};

cr_x192(t) = {
  my(P);
  if(t==5,P=[164608718400/3721,108625331919424320000/381555061],
    if(t==8,P=[90576921600/671898241,2084118626304000/2488039186423],error("unknown t")));
  [cr_x192_model(t),P];
};

\\ Check the normalized cubic and test the finite-field halving argument
\\ over ALL admissible k, including those not drawn from the t parameter.
cr_halving() = {
  my(t='t,e=(t^2+4)^2/(8*t*(t^2-4)),k=(e+1)/(e-1),L=4/(e+1)^2,E=cr_x192_model(t));
  my(D,j,w,X,count=0);
  if(E.a2!=-L*(1+k^2) || E.a4!=L^2*k^2 || k!=((t^2+4*t-4)/(t^2-4*t-4))^2 || 2*(k+1)!=(2*(t^2+4)/(t^2-4*t-4))^2,error("X192i normalization"));
  forprime(q=3,499,for(i=2,q-2,
    k=Mod(i,q);if(!issquare(k) || !issquare(2*(k+1)),next);
    E=ellinit([0,-1-k^2,0,k^2,0]);D=k^2-1;count++;
    if(ellcard(E)%16,error("lost factor 16"));
    if(q%4==1,
      if(issquare(D),next);
      X=if(issquare(k-1),k,-k);j=0,
      j=if(issquare(D),k,1);w=sqrt(if(j==1,-D,D));
      if(!issquare(w),w=-w);X=j*(j+w);
    );
    if(!issquare(X) || !issquare(X-1) || !issquare(X-k^2),error("halving"));
    if(ellmul(E,[X,sqrt(X*(X-1)*(X-k^2))],2)!=[j^2,0],error("wrong double"));
  ));
  print("normalized X192i checks=",count);
};

\\ A second search via the quartic, not restricted to the small (u,v) grid.
cr_quartic(height=10000) = {
  my(d,L,n=0,m=0,z,t,E,F,ch,ranks,positive=0,zero=0,points=0,P);
  forprime(p=5000,20000,
    d=kronecker(-1,p)*p;
    L=hyperellratpoints(d*(x^2+1)*(3*x^2-1),height);
    if(#L,n++);
    for(i=1,#L,
      z=L[i][1];if(z<=0 || L[i][2]<=0,next);
      t=(z+1)/2;E=cr_tate(t);
      if(!issquare(E.disc/d) || ellorder(E,[0,0])!=12,error("bad quartic point"));
      setrand(1);F=ellminimalmodel(E,&ch);ranks=ellrank(F);
      positive+=(ranks[1]>0);zero+=(ranks[2]==0);
      m++;print("quartic|",p,"|",z,"|",t,"|",ranks[1],"|",ranks[2]);
      if(#ranks[4],
        P=ellchangepointinv(ranks[4][1],ch);
        if(!ellisoncurve(E,P) || ellorder(E,P)!=0,error("quartic point witness"));
        points++;print("start|",p,"|",P);
      );
    );
  );
  print("quartic exponents=",n," positive parameters=",m," rank>0=",positive," rank=0=",zero," explicit starts=",points);
};

\\ Independent X:Z arithmetic. After Stage 1, walk adjacent multiples of Q
\\ by differential addition and check only prime indices in (5, bound].
cr_double(U,a24) = {
  my(s=(U[1]+U[2])^2,d=(U[1]-U[2])^2);
  [s*d,(s-d)*(d+a24*(s-d))];
};

cr_add(U,V,W) = {
  my(g=(U[1]+U[2])*(V[1]-V[2]),h=(U[1]-U[2])*(V[1]+V[2]));
  [W[2]*(g+h)^2,W[1]*(g-h)^2];
};

cr_walk(p,A,x,bound) = {
  my(N=2^p-1,U=[Mod(x,N),Mod(1,N)],a24=Mod((A+2)/4,N),Q=U,V=cr_double(U,a24),W,g);
  my(bits=binary(48*60));
  for(i=2,#bits,
    W=cr_add(Q,V,U);
    if(bits[i],Q=W;V=cr_double(V,a24),V=W;Q=cr_double(Q,a24));
  );
  if(gcd(lift(Q[2]),N)!=1,error("unexpected Stage 1 gcd"));
  U=Q;V=cr_double(Q,a24);
  for(i=3,bound,
    W=cr_add(V,Q,U);U=V;V=W;
    if(i>5 && isprime(i),
      g=gcd(lift(V[2]),N);
      if(g==N,error("full gcd"));
      if(g>1,return([i,g]));
    );
  );
  [0,1];
};

cr_verify() = {
  my(K=nfinit(y^2-2),E,T,P,t='t,D,r,h,A,C,p,q=30765841,F);
  forstep(a=-1,1,2,
    E=ellinit([0,a,0,-a,0]);T=ellinit(elltwist(E,8));
    if(ellrank(E)[2] || ellrank(T)[2],error("rank bound not zero"));
    if(elltors(E)[1]!=elltors(ellinit(E[1..5],K))[1],error("new torsion"));
    print("modular coefficient=",a," ranks=0,0 torsion=",elltors(E)[1]);
  );
  E=cr_tate(t);T=[0,0];
  D=t^12*(2*t-1)^6*(2*t^2-2*t+1)^3*(3*t^2-3*t+1)^4*(6*t^2-6*t+1)/(t-1)^24;
  if(E.disc!=D || ellmul(E,T,12)!=[0] || ellmul(E,T,6)==[0] || ellmul(E,T,4)==[0],error("Tate identity"));
  r=ellmul(E,T,6)[1];h=ellmul(E,T,3)[1]-r;
  if(3*r^2+E.b2*r/2+E.b4/2!=h^2 || r^3+E.b2*r^2/4+E.b4*r/2+E.b6/4!=0,error("Montgomery shift"));
  print("symbolic discriminant, order 12 and Montgomery shift OK");
  for(i=1,5,
    if(i<=3,p=[6361,7369,18313][i];C=cr_twelve(p),C=cr_x192([5,8][i-3]));
    E=C[1];P=C[2];
    if(!ellisoncurve(E,P) || ellorder(E,P)!=0,error("bad start"));
    if(i<=3,
      if(!isprime(p) || p%4!=1 || !issquare(E.disc/p) || ellorder(E,T)!=12,error("wrong discriminant or torsion"));
      r=ellmul(E,T,6)[1];h=ellmul(E,T,3)[1]-r;A=(3*r+E.b2/4)/h;
      if(gcd(numerator(E.disc)*denominator(E.disc)*denominator(P[1])*denominator(P[2]),2^p-1)!=1,error("bad Mersenne reduction"));
      print("mont|",p,"|",A,"|",(P[1]-r)/h);
      if(p==18313,
        if(cr_walk(p,A,(P[1]-r)/h,50000)!=[42727,30765841],error("prime walk failed"));
        print("M18313 prime walk B1=5 B2=50000: first hit 42727, gcd 30765841");
        F=ellinit(E[1..5],q);
        if(!isprime(q) || Mod(2,q)^p!=1 || ellcard(F)!=30763440 || ellorder(F,P)!=854540,error("factor witness"));
        print("M18313 q=",q," cardinality=",ellcard(F)," point order=",ellorder(F,P));
      );
    );
    print("curve ",i," torsion=",elltors(E)[2]," start infinite");
  );
};

\\ Exhaustive parameter scan. A missing generator from ellrank is inconclusive.
cr_search(limit=380) = {
  my(d,p,t,E,F,ch,L,P,n=0,k=0);
  for(t0=3,50,
    setrand(1);E=cr_x192_model(t0);F=ellminimalmodel(E,&ch);L=ellrank(F);
    if(#L[4],print("X192i|",t0,"|",ellchangepointinv(L[4][1],ch)));
  );
  for(u=1,limit,for(v=1,limit,
    if(u==v || gcd(u,v)!=1,next);
    d=core((u^2+v^2)*(3*u^2-v^2));p=abs(d)/gcd(2,d);
    if(p<5000 || p>20000 || !isprime(p) || p%4!=if(d>0,1,3),next);
    setrand(1);n++;t=(u+v)/(2*v);E=cr_tate(t);F=ellminimalmodel(E,&ch);
    L=ellrank(F);
    print("candidate|",p,"|",u,"|",v,"|",d,"|",L[1],"|",L[2]);
    if(#L[4],
      P=ellchangepointinv(L[4][1],ch);
      if(!ellisoncurve(E,P) || ellorder(E,P)!=0,error("rank witness"));
      k++;print("witness|",p,"|",P);
    );
  ));
  print("candidates=",n," with point=",k);
};

\\ Control primes are 1 or 7 mod 8, and nonsplit in Q(sqrt(p)).
\\ Matched primes also satisfy q=1 mod 2p. Neither panel assumes q divides M_p.
cr_panel(p,bits,res,matched,count,B1,B2,holdout=0) = {
  my(lo=2^(bits-1),step=if(matched,8*p,8),base=if(matched,lift(chinese(Mod(1,p),Mod(res,8))),res),
    start=(lo-base+step-1)\step,end=(2*lo-1-base)\step,seen=Map(),q,n,r,E,P,g,z,F,curves,H,hit);
  setrand(20261213+bits*1000000+p*100+res*2+matched+holdout*100000000);
  curves=[cr_twelve(p),cr_x192(5),cr_x192(8)];
  while(#seen<count,
    q=base+step*(start+random(end-start+1));
    if(mapisdefined(seen,q) || (!matched && kronecker(p,q)!=-1) || !isprime(q),next);
    mapput(seen,q,1);
    for(i=1,4,
      if(i==4,
        H=ecmf_model(2,#seen+holdout*1024,q);if(!#H,error("degenerate AM"));
        E=H[1];P=H[2],
        H=curves[i];E=ellinit(H[1][1..5],q);P=H[2];
      );
      if(!#E || !ellisoncurve(E,P),error("bad reduction"));
      n=ellcard(E);F=factor(n);r=ellorder(E,P,[n,F]);
      if(n%r || (q+1-n)^2>4*q || ellmul(E,P,r)!=[0],error("order"));
      if(i==1 && (n%12 || (matched && (n%24 || kronecker(p,q)!=1))),error("torsion"));
      if(i>1 && n%16,error("lost factor 16"));
      z=r/gcd(r,48);F=factor(z);
      for(j=1,matsize(F)[1],g=F[j,1];z/=g^min(F[j,2],logint(B1,g)));
      hit=if(z==1,2,if(z>B1 && z<=B2 && isprime(z),1,0));
      print(p,",",bits,",",res,",",matched,",",q,",",i,",",n,",",r,",",hit);
    );
  );
};
