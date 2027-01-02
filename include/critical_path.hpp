// Private diagnostic only. Host monotonic time in ns. Never emit text, token
// IDs, route identities, device addresses, or payloads. No GPU events/fences.
#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
namespace sx_path {
using Ns=long long;
using Clock=std::chrono::steady_clock;
inline Ns now() {
    static const auto start=Clock::now();
    return 1+std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
inline bool enabled(){
    static const bool yes=[](){auto s=std::getenv("SX_PATH");return s && std::strcmp(s,"1")==0;}();
    return yes;
}
// A single isolated decode stream, with multiple model/CPU workers.
// Sample approximately one layer per forward. No worker writes to stderr.
constexpr unsigned capacity=12288;
struct Event {
    char kind='?';
    unsigned seq=0;
    int layer=0,t=0,id=0;
    Ns a=0,b=0,c=0,d=0,e=0,f=0,g=0,h=0,i=0,j=0,k=0,l=0;
};
struct Slot { std::atomic<bool> ready{false}; Event event; };
inline Slot events[capacity];
inline std::atomic<unsigned> reserved{0};
inline std::atomic<int> live{0};
inline bool sample(unsigned seq,int layer,int t) {
    // Rotate the selected offset in every 41 mailboxes. A fixed stride of
    // 41 would target one layer forever with 40 trunk and 1 draft request.
    const unsigned slot=(7u+17u*((seq/41u)%41u))%41u;
    return enabled() && seq && seq%41u==slot && layer>=0 && layer<40 && t>0 &&
           live.load(std::memory_order_acquire)==t;
}
inline void record(const Event& ev) {
    unsigned ticket=reserved.fetch_add(1,std::memory_order_relaxed);
    if(ticket>=capacity)return;
    auto& slot=events[ticket];
    slot.event=ev;
    slot.ready.store(true,std::memory_order_release);
}
struct Times {
    std::atomic<Ns> count{0},accepted{0},fw{0},read{0},rollback{0},seed{0};
};
inline Times widths[17];
inline std::atomic<Ns> failed{0},draft_calls{0},draft_empty{0},draft_ns{0},other{0};
inline void draft(double ms,int offers) {
    if(!enabled())return;
    ++draft_calls;
    if(offers==0)++draft_empty;
    draft_ns+=Ns(ms*1000000.+.5);
}
struct Window {
    int t=0; Ns begin=0,end=0,scored=0,rolled=0;
    explicit Window(int width){
        if(!enabled())return;
        if(width<1||width>16){++other;return;}
        int was=0;
        if(!live.compare_exchange_strong(was,width)){++other;return;}
        t=width;begin=now();
    }
    void forwarded() {if(t){end=now();live.store(0,std::memory_order_release);}}
    void score(){if(t)scored=now();}
    void restore(){if(t)rolled=now();}
    void close(int kept,bool ok=true){
        if(!t)return;
        Ns finish=now();
        if(!end)live.store(0,std::memory_order_release);
        if(t==1)rolled=scored=end;
        if(!ok||!end||scored<end||rolled<scored||finish<rolled||kept<0||kept>=t){++failed;t=0;return;}
        Times& b=widths[t];
        b.accepted+=kept;b.fw+=end-begin;
        b.read+=scored-end;b.rollback+=rolled-scored;b.seed+=finish-rolled;
        ++b.count;t=0;
    }
    ~Window(){if(t)close(0,false);}
};
struct Cpu;
inline thread_local Cpu* task=nullptr;
struct Cpu {
    Event ev;
    bool selected;
    Cpu(unsigned seq,int layer,int t):selected(sample(seq,layer,t)){
        if(selected){ev={'C',seq,layer,t,0};ev.a=now();task=this;}
    }
    void work(int threads,int slots,int uniq,int tg,int td){
        if(!selected)return;
        ev.id=threads;ev.f=slots;ev.g=uniq;ev.h=tg;ev.i=td;ev.b=now();
    }
    void done(){if(selected)ev.c=now();}
    void publish(){
        if(selected){ev.d=now();task=nullptr;record(ev);selected=false;}
    }
    ~Cpu(){if(selected)task=nullptr;}
};
struct Math {
    Cpu* cpu=task; Ns begin=cpu?now():0;
    ~Math(){if(cpu){cpu->ev.e+=now()-begin;++cpu->ev.j;}}
};
struct Gpu;
inline thread_local Gpu* layer_event=nullptr;
struct Gpu {
    Event ev;
    bool selected;
    Gpu(unsigned seq,int layer,int t,int rank):selected(sample(seq,layer,t)){
        if(selected){ev={'G',seq,layer,t,rank};ev.a=now();layer_event=this;}
    }
    void routed(){if(selected)ev.b=now();}
    void ready(bool early,Ns a=0,Ns b=0,Ns c=0){
        ++ev.h;
        if(early)++ev.i;
        else if(!ev.c){ev.c=a;ev.d=b;ev.e=c;}
        else ++ev.l; // do not conflate independent intervals
    }
    ~Gpu(){
        if(selected){ev.f=now();layer_event=nullptr;record(ev);}
    }
};
inline void meet(Ns publish,Ns wait){
    if(layer_event){
        auto& ev=layer_event->ev;
        ++ev.g;ev.j+=publish;ev.k+=wait;
    }
}
// Only the consumer of Model::stats prints, after the model has reached a
// reporting boundary. Producers never wait for the reader or recycle a slot.
inline void flush() {
    if(!enabled())return;
    static std::mutex mu;
    static unsigned pos=0;
    static Ns count=-1;
    std::lock_guard<std::mutex> lock(mu);
    unsigned n=reserved.load();
    Ns total=draft_calls.load()+failed.load()+other.load();
    for(int i=1;i<=16;i++)total+=widths[i].count.load();
    if(count==total && n==pos)return;
    count=total;
    while(pos<n && pos<capacity && events[pos].ready.load(std::memory_order_acquire)){
        const auto& v=events[pos++].event;
        std::fprintf(stderr,"SXCP %c %u %d %d %d %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
            v.kind,v.seq,v.layer,v.t,v.id,v.a,v.b,v.c,v.d,v.e,v.f,v.g,v.h,v.i,v.j,v.k,v.l);
    }
    for(int i=1;i<=16;i++){
        Times& v=widths[i];
        if(!v.count.load())continue;
        std::fprintf(stderr,"SXCP W %d %lld %lld %lld %lld %lld %lld\n",i,v.count.load(),v.accepted.load(),
                     v.fw.load(),v.read.load(),v.rollback.load(),v.seed.load());
    }
    std::fprintf(stderr,"SXCP B %u %u %lld %lld %lld %lld %lld\n",pos,n,draft_calls.load(),draft_empty.load(),
                 draft_ns.load(),failed.load(),other.load());
}
} // namespace sx_path

namespace maya::sycl_compat::ds4 {
inline void sx_timed_wait(cudaStream_t s, const unsigned* seq_ptr, unsigned seq) {
    auto* event = ::sx_path::layer_event;
    if (!event || event->ev.seq != seq || !seq_ptr) { host_wait(s, seq_ptr, seq); return; }
    const volatile unsigned* p = seq_ptr;
    if (p == nullptr || *p == seq) { event->ready(true); return; }
    const auto begin = ::sx_path::now();
    Prof& P = prof();
    const double p0 = P.mode ? Prof::now() : 0.0;
    queue_of(s).wait_and_throw();   // (Level Zero may hold a queue's commands until it is asked for them; rethrow DEVICE_LOST)
    const auto drained = ::sx_path::now();
    const auto t0 = std::chrono::steady_clock::now();
    bool said = false;
    for (unsigned n = 0; *p != seq; ++n) {
        if ((n & 1023u) == 1023u) {
            std::this_thread::yield();
            if (!said && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(120)) {
                std::fprintf(stderr, "maya-ds4 (Intel): the host's answer %u has not come in 120 s (it holds %u)\n", seq,
                             (unsigned) *p);
                std::fflush(stderr);
                said = true;
            }
        }
    }
    event->ready(false,begin,drained,::sx_path::now());
    if (P.mode) P.add("(gate) the host's answer awaited", 0, Prof::now() - p0);
}
}

namespace sx_handoff {
inline std::atomic<unsigned long long> ticks{0},moves{0},late{0},missing{0},expired{0},us{0};
}
