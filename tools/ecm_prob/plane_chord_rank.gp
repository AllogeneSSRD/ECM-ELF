\\ Coefficient checks for the chord-law lower bound. Characteristic zero.
\\ A tensor has rows (u,r),(v,s),(w,t). On decomposables these rows are
\\ X(x,y), Y(x,y), Z(x,y). This script checks identities, not the full proof.
pc_rank()={
  my(q=3*u*w+3*s*t+h*w*t+a*(u*s-r*v)+d*(u*t-r*w)+e*(v*t-s*w));
  my(vars=[u,r,v,s], crit=[(-3*t+e*w)/a,e*t/a,-d*w/a,(-3*w-d*t)/a]);
  my(remn=h*w*t-(3*w+d*t)*(3*t-e*w)/a-d*e*w*t/a);
  my(sub=[X*x,X*y,Y*x,Y*y,Z*x,Z*y], all=[u,r,v,s,w,t]);
  my(f=X^3+Y^3+h*X*Y*Z+Z^2*(l*X+m*Y)+b*Z^3);
  my(alpha=deriv(f,X)*x+deriv(f,Y)*y,beta=3*x^2*X+3*y^2*Y+h*x*y*Z);
  my(rx=alpha*x-beta*X, g=h/3, predicted, delta);
  if(substvec(q,all,sub)!=Z*beta,error("rank-one restriction"));
  for(i=1,4,if(substvec(deriv(q,vars[i]),vars,crit)!=0,error("stationary system")));
  if(substvec(q,vars,crit)!=remn || remn!=(3*e*w^2+(h*a-9)*w*t-3*d*t^2)/a,error("Schur complement"));
  if(substvec(remn,[d,e,a],[0,0,9/h])!=0,error("graph"));
  predicted=3*(s+g*w)*(v-r)+c*((u+g*t)*(s+g*w)-v*r);
  delta=substvec(predicted,all,sub)-rx;
  if(subst(delta,Z,0)!=0,error("plane restriction"));
  if(subst(subst(deriv(delta,Z),Z,0),Y,0)!=X*(-h*x*y+c*g*x^2),error("coefficient mismatch"));
  print("chord rank identities OK; mismatch coefficient = ",-h);
};
pc_rank();
