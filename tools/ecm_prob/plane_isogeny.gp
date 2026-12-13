\\ Independent group/point order oracle. Run from tools/ecm_prob.
read("mersenne_tate.gp");

\\ k, B, B*x, B^2*y, rational torsion order.
pi_models = [[3/4,64/7,-256/7,9216/49,8],[3/7,49/10,-49/5,343/25,8],[161/289,1,-361/200,52003/24000,16],[41/841,1,-2401/2645,41209/3650100,16],[7/25,2,-169/144,637/1728,4]];

pi_model(c,q=0) = {
  my(k=c[1],b=c[2],a=2*(1+k^2)/(1-k^2),E=ellinit([0,a*b,0,b^2,0],q),P=c[3..4]);
  if(!ellisoncurve(E,P),error("invalid start"));
  if(!q && (elltors(E)[2]!=[c[5]/2,2] || ellorder(E,P)!=0),error("wrong torsion or finite start"));
  [E,P];
};

pi_panel(p,res,count,bits=45) = {
  my(lo=2^(bits-1),step=24*p,o=lift(chinese(Mod(1,p),Mod(res,24))),l=(lo-o+step-1)\step,r=(2*lo-1-o)\step);
  my(q,seen=Map(),c,m,h,sig,am,b1=if(bits==45,4096,50000));
  setrand(1202600000+bits*1000000+p*32+res);
  for(i=1,count,
    until(!mapisdefined(seen,q) && isprime(q),q=o+step*(l+random(r-l+1)));
    mapput(seen,q,1);
    sig=30000000000+p*1000000+res*30000+i;
    am=ecmf_model(2,sig,q);
    h=mt_hit(am[1],am[2],b1,b1*100);
    print1(p,",",q,",",sig,",",h[1],",",h[2],",",h[3]);
    for(j=1,#pi_models,
      c=pi_models[j];m=pi_model(c,q);h=mt_hit(m[1],m[2],b1,b1*100);
      if(h[1]%c[5] || (c[1]==7/25 && (kronecker(2,q)!=1 || h[1]%16)),error("lost torsion"));
      print1(",",h[1],",",h[2],",",h[3]);
    );
    print();
  );
};

pi_check() = {
  my(m,b,P);
  if(elltors(ellinit([0,337/144,0,1,0]))[2]!=[8,2],error("wrong untwisted model"));
  for(j=1,#pi_models,
    pi_model(pi_models[j]);m=pi_model(pi_models[j],1000003);b=pi_models[j][2];
    for(i=1,4,
      P=ellmul(m[1],m[2],[1,-17,297,6543][i]);
      print(j,",",[1,-17,297,6543][i],",",lift(Mod(P[1]/b,1000003)),",",lift(Mod(P[2]/b^2,1000003)));
    );
  );
};
