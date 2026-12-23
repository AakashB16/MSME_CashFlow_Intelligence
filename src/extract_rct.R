# Flattens the seven microcredit RCT files (original R workspace) to one tidy CSV.
# Usage: Rscript --vanilla src/extract_rct.R <in.RData> <out.csv>
a <- commandArgs(TRUE); e <- new.env(); load(a[1], envir = e)
s <- c("angelucci","attanasio","augsberg","banerjee","crepon","karlan","tarozzi")
country <- get("study_country", e)
v <- c("cluster_id","treatment","existingbusiness","urban","takeup",
       "revenues","expenditures","profit","revenues_non_imputed","expenditures_non_imputed","profit_non_imputed",
       "consumption","temptation","consumerdurables","district","village_rand","timegap","loan_amount")
out <- do.call(rbind, lapply(seq_along(s), function(i) {
  n <- length(get(paste0(s[i], "_treatment"), e))
  d <- data.frame(study = s[i], country = trimws(country[i]), row_in_study = seq_len(n))
  for (k in v) { nm <- paste0(s[i], "_", k)
    d[[k]] <- if (exists(nm, e)) { x <- get(nm, e); if (is.factor(x)) x <- as.character(x); if (length(x) %in% c(1, n)) x else NA } else NA }
  d$ppp <- get("USD_PPP_conversion", e)[i]; d$to2009 <- get("USD_convert_to_2009_dollars", e)[i]
  d }))
write.csv(out, a[2], row.names = FALSE, na = "")
cat(nrow(out), "rows\n"); print(ls(e)[grepl("standard", ls(e))])
for (n in ls(e)[grepl("standard", ls(e))]) { x <- get(n, e); if (is.numeric(x)) print(c(n, format(x, digits=5))) }
