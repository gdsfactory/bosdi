/* Independent direct producer inspection, before BOSDI setup. */
#include "../../include/osdi_current.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
int main(int argc, char **argv) {
    assert(argc == 2);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    assert(lib);
    assert(*(uint32_t *)dlsym(lib,"OSDI_DESCRIPTOR_SIZE") == sizeof(OsdiDescriptor));
    OsdiDescriptor *d=dlsym(lib,"OSDI_DESCRIPTORS");
    assert(d);
    OsdiParamOpvar *params=(void *)d->param_opvar;
    size_t matches=0;
    void *m=calloc(1,d->model_size), *i=calloc(1,d->instance_size);
    char *names[]={NULL}; double vals[]={0};
    OsdiSimParas sim={.names=(void *)names,.vals=vals,.names_str=(void *)names,.vals_str=names};
    OsdiInitInfo info={0};
    void (*setup)(void *,void *,OsdiSimParas *,OsdiInitInfo *)=d->setup_model;
    setup(NULL,m,&sim,&info);
    assert(info.flags == 0 && info.num_errors == 0);
    for (size_t id=0;id<d->num_params;id++) {
        if (strcmp(params[id].name[0],"port_references")) continue;
        matches++;
        assert((params[id].flags & 3)==0 && params[id].len==2);
        void *(*access)(void *,void *,uint32_t,uint32_t)=d->access;
        double *p=access(i,m,id,0);
        assert(p && (char *)(p+2) <= (char *)m+d->model_size);
        assert(p[0]==1.0 && p[1]==4.0);
        p=access(i,m,id,1); /* SET marks the whole array given. */
        p[0]=7; p[1]=11;
        setup(NULL,m,&sim,&info);
        assert(p[0]==7 && p[1]==11);
    }
    assert(matches==1);
    puts("one real len=2 descriptor; contiguous defaults and complete SET verified");
    free(i);free(m);dlclose(lib);
}
