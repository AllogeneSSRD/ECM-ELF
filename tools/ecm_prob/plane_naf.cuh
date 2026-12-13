// Host-side experiment included in benchmark<Cubic> only in the NAF build.
    std::ifstream file("tables.bin",std::ios::binary);
    file.exceptions(std::ios::badbit|std::ios::failbit);
    auto read=[&](auto* dst,size_t count) {
        file.read(reinterpret_cast<char*>(dst),sizeof(*dst)*count);
    };
    int header[5];
    read(header,5);
    if (header[0]!=int(p)||header[1]!=int(length)||header[2]<2||header[2]>3||
        header[3]<1||header[3]>256||header[4]!=8)throw std::runtime_error("bad header");
    const int modes=header[2];
    if(modes==3 && plan->bound>(F::modulus-1)/15)throw std::runtime_error("unsafe unsigned plan");
    std::vector<int> digits_naf(header[3]);
    read(digits_naf.data(),digits_naf.size());
    std::vector<int> nonzero;
    for(int d:digits_naf)if(d){
        if(!(d&1)||d>127||d< -127)throw std::runtime_error("bad digit");
        nonzero.push_back(d);
    }
    if(nonzero.empty())throw std::runtime_error("no additions");
    const size_t plane=size_t(length)*batch;
    Buffer<uint32_t> states(4*stride*modes),scratch(5*stride),upload(3*stride);
    Buffer<V> sp(7*plane),dict(3*64*plane*modes),fixed(3*length*modes);
    std::vector<uint32_t> buf(3*stride),line(3*shape.words);
    auto load=[&](uint32_t* dst) {
        read(line.data(),line.size());
        for(unsigned r=0;r<3;r++)for(unsigned i=0;i<batch;i++)
            std::copy_n(line.data()+r*shape.words,shape.words,buf.data()+r*stride+i*shape.words);
        check(cudaMemcpy(dst,buf.data(),3*stride*sizeof(uint32_t),cudaMemcpyHostToDevice));
    };
    auto mix=k::inverse<F,false,Cubic,false,true,false,false,false,threads,false,false,0,true,true>;
    auto polar1=k::inverse<F,false,Cubic,false,true,false,false,false,threads,false,false,0,true,false,5>;
    auto polarS=k::inverse<F,false,Cubic,false,true,false,false,false,threads,false,false,0,true,false,6>;
    auto polarU=k::inverse<F,false,Cubic,false,true,false,false,false,threads,false,false,0,true,false,7>;
    cudaGraphExec_t execs[2][3]{};
    const char* names[]={"am","signed","unsigned"};
    for(int mode=0;mode<modes;mode++){
        const auto ff=mode==1?fw1:fw0;
        const auto gg=mode==1?polarS:polarU;
        auto* state=states.p+mode*4*stride;
        auto* base=dict.p+mode*3*64*plane;
        auto* common=fixed.p+mode*3*length;
        std::vector<uint32_t> seed(3*stride);
        load(state);
        seed=buf;
        load(upload.p);
        Shape single=shape;single.curves=1;
        check(cudaMemcpy(upload.p,line.data(),line.size()*4,cudaMemcpyHostToDevice));
        ff<<<3,threads,sm,st>>>(common,upload.p,single,tables,{{0,1,2}});
        check(cudaStreamSynchronize(st));
        k::PlaneInput args[128]{};
        for(unsigned index=0;index<64;++index) {
            load(upload.p);
            ff<<<3*batch,threads,sm,st>>>(base+3*index*plane,upload.p,shape,tables,{{0,1,2}});
            check(cudaStreamSynchronize(st));
            for(unsigned sign=0;sign<2;++sign){
                auto& arg=args[2*index+sign];
                arg.entry=base+3*index*plane;
                arg.fixed=common;
                arg.negative=bool(sign);
                unsigned offsets[5];read(offsets,5);
                for(int i=0;i<5;i++)arg.offset[i]=F::encode(F::literal(offsets[i]));
            }
        }
        for(int path=0;path<2;++path) {
            const auto& seq=path?nonzero:digits_naf;
            check(cudaMemcpy(state,seed.data(),3*stride*sizeof(uint32_t),cudaMemcpyHostToDevice));
            check(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
            for(int d:seq){
                const bool neg=d<0;
                const unsigned idx=std::abs(d)/2;
                ff<<<3*batch,threads,sm,st>>>(sp.p,state,shape,tables,{{0,1,2}});
                if(!mode){
                    am<<<dim3(batch,4),threads,im,st>>>(scratch.p,sp.p,bias.p,shape,tables,{},{},{});
                    ff<<<4*batch,threads,sm,st>>>(sp.p,scratch.p,shape,tables,{{0,1,2,3}});
                    prod<<<dim3(batch,d?4:3),threads,im,st>>>(state,sp.p,sp.p,shape,tables,{{0,2,1,0}},{{1,3,2,3}},{});
                    if(!d)continue;
                    ff<<<3*batch,threads,sm,st>>>(sp.p,state,shape,tables,{{0,1,3}});
                    mix<<<dim3(batch,3),threads,im,st>>>(scratch.p,sp.p,base+3*idx*plane,shape,tables,{},{},{bias.p,neg});
                    k::point_sums<<<dim3(batch,2),threads,0,st>>>(scratch.p+3*stride,state,scratch.p,shape,{{2,2}},{{2,2}},neg?2:1);
                    ff<<<4*batch,threads,sm,st>>>(sp.p,scratch.p,shape,tables,{{0,3,4,1}});
                    prod<<<dim3(batch,3),threads,im,st>>>(state,sp.p,sp.p,shape,tables,{{0,2,1}},{{1,3,2}},{});
                }else{
                    auto first=layers[mode==1?2:0],last=layers[mode==1?3:1];
                    first<<<dim3(batch,3),threads,im,st>>>(scratch.p,sp.p,bias.p,shape,tables,{},{},{});
                    ff<<<3*batch,threads,sm,st>>>(sp.p,scratch.p,shape,tables,{{0,1,2}});
                    last<<<dim3(batch,3),threads,im,st>>>(state,sp.p,bias.p,shape,tables,{},{},{});
                    if(!d)continue;
                    // Leave Y at slot 5 for the second layer.
                    ff<<<3*batch,threads,sm,st>>>(sp.p+4*plane,state,shape,tables,{{0,1,2}});
                    polar1<<<dim3(batch,5),threads,im,st>>>(scratch.p,sp.p+4*plane,bias.p,shape,tables,{},{},args[2*idx+neg]);
                    ff<<<5*batch,threads,sm,st>>>(sp.p,scratch.p,shape,tables,{{0,1,2,3,4}});
                    gg<<<dim3(batch,3),threads,im,st>>>(state,sp.p,bias.p,shape,tables,{},{},{});
                }
            }
            cudaGraph_t graph;
            check(cudaStreamEndCapture(st,&graph));
            auto& exec=execs[path][mode];
            check(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0));
            check(cudaGraphDestroy(graph));
            check(cudaGraphLaunch(exec,st));check(cudaStreamSynchronize(st));
            check(cudaMemcpy(buf.data(),state,3*stride*sizeof(uint32_t),cudaMemcpyDeviceToHost));
            for(unsigned row=0;row<3;row++)for(unsigned j=1;j<batch;j++)
                if(!std::equal(buf.begin()+row*stride,buf.begin()+row*stride+shape.words,
                               buf.begin()+row*stride+j*shape.words))throw std::runtime_error("lane mismatch");
            std::ofstream out(std::string(names[mode])+std::to_string(path),std::ios::binary);
            for(unsigned row=0;row<3;row++)out.write(reinterpret_cast<char*>(buf.data()+row*stride),4*shape.words);
            if(!out)throw std::runtime_error("output");
        }
    }
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    for(int path=0;path<2;path++){
        const int reps=path?8:1;
        for(int r=-6;r<24;r++)for(int i=0;i<modes;i++){
            int mode=((r+6)+(r%2==0?i:modes-i-1))%modes;
            check(cudaEventRecord(begin,st));
            for(int j=0;j<reps;j++)check(cudaGraphLaunch(execs[path][mode],st));
            check(cudaEventRecord(end,st));check(cudaEventSynchronize(end));
            float ms;check(cudaEventElapsedTime(&ms,begin,end));
            if(r>=0)printf("%u,%u,%u,%d,%d,%s,%.6f\n",p,length,batch,path,r,names[mode],ms);
        }
        for(int i=0;i<modes;i++)check(cudaGraphExecDestroy(execs[path][i]));
    }
    check(cudaEventDestroy(end));check(cudaEventDestroy(begin));
