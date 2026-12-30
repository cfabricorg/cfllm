include build/chpl/Makefile.reference

check-reference:
	$(CHPL_COMPILER) $(CHPL_CFLAGS) -I. -c tests/chapel-reference.c -o build/chpl/test.o
	$(CHPL_LINKER) build/chpl/test.o build/chpl/dense.o build/chpl/draft.o build/chpl/head.o build/chpl/batch.o build/chpl/verify.o build/chpl/shortlist.o $(CHPL_LDFLAGS) -o build/chpl/test
	./build/chpl/test
