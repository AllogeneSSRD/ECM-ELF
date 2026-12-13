// Included inside the private copy of inverse()'s spectral product function.
if constexpr (Plane >= 5) {
    const size_t stride=size_t(shape.curves)*shape.length;
    const unsigned row=blockIdx.y;
    const auto scale=[](V v,unsigned m){
        return F::mul(v,V{unsigned((U(m)<<32)%q1),unsigned((U(m)<<32)%q2)});
    };
    if constexpr (Plane==5) {
        const auto* q=input.entry+size_t(blockIdx.x)*shape.length;
        const auto d=q[j], e=q[stride+j];
        auto s=q[2*stride+j];
        if (input.negative) s=F::sub(V{},s);
        const auto X=x[j],Y=y[j],Z=x[2*stride+j];
        const auto off=F::mul(bias[j],input.offset[row]);
        if (row<3) {
            const auto R=F::sub(F::add(input.fixed[j],e),scale(d,5));
            const auto T=F::sub(F::add(input.fixed[shape.length+j],scale(d,12)),F::add(e,e));
            if (row==0) return F::add(off,F::sub(F::mul(Y,T),F::mul(Z,s)));
            if (row==1) return F::add(off,F::sub(F::mul(X,s),F::mul(Y,R)));
            return F::add(off,F::sub(F::mul(Z,R),F::mul(X,T)));
        }
        const auto minusB=F::add(d,F::add(e,e));
        const auto sy=F::mul(s,Y);
        if (row==3) {
            const auto A=F::sub(scale(d,8),F::add(e,e));
            return F::add(off,F::add(F::sub(F::mul(X,A),F::mul(Z,minusB)),scale(sy,11)));
        }
        const auto C=F::add(input.fixed[2*shape.length+j],scale(F::add(d,e),6));
        return F::add(off,F::sub(F::sub(F::mul(Z,C),F::mul(X,minusB)),F::add(sy,sy)));
    } else {
        const auto u=x[j],v=y[j],w=x[2*stride+j],h=x[3*stride+j],d=x[4*stride+j];
        const auto off=scale(bias[j],Plane==6?4:(row==0?14:1));
        if(row==1)return F::add(off,F::sub(F::mul(u,d),F::mul(v,h)));
        const auto g=F::add(x[5*stride+j],F::add(F::add(u,u),scale(v,11)));
        if(row==0)return F::add(off,F::sub(F::mul(w,d),F::mul(v,g)));
        return F::add(off,F::sub(F::mul(u,g),F::mul(w,h)));
    }
}
