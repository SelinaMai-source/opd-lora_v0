# v3.2 experimental manuscript update

- [Standalone report PDF](PGDR_OPSD_v3_2_experimental_update.pdf)
- [Source ZIP](PGDR_OPSD_v3_2_LaTeX.zip)
- [LaTeX source, bibliography, and figure assets](source)
- [Compilation log](compile.log)

The LaTeX files include complete replacement sections for the experimental
setup, experiments, conclusion, and appendix. The standalone driver compiles
these sections. Building the original ACL manuscript additionally requires the
rest of its source.

Build from the checked-in source directory or from the extracted ZIP with
pdfLaTeX and BibTeX.

```bash
pdflatex -halt-on-error -interaction=nonstopmode experimental_report.tex
bibtex experimental_report
pdflatex -halt-on-error -interaction=nonstopmode experimental_report.tex
pdflatex -halt-on-error -interaction=nonstopmode experimental_report.tex
```

The [result tables](../tables) retain the underlying numeric precision and
separate the evaluation protocols.
