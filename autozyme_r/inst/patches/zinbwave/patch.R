# Lifted from autozyme task test_zinbwave.
if (requireNamespace("zinbwave", quietly=TRUE)) {
ns <- asNamespace("zinbwave")
version <- utils::packageVersion("zinbwave")
optimizer <- c("m","Y","commondispersion","maxiter","stop.epsilon","verbose","BPPARAM")
dispersion <- c("J","mu","epsilon","Y","commondispersion","BPPARAM")
initializer <- c("m","Y","nb.repeat","it.max","BPPARAM")
expected <- list(zinbOptimize=optimizer, nbOptimize=optimizer,
    zinbOptimizeDispersion=append(dispersion,"logitPi",2),
    nbOptimizeDispersion=dispersion, zinbInitialize=initializer, nbInitialize=initializer,
    orthogonalizeTraceNorm=c("U","V","a","b"),
    zinb.loglik=c("Y","mu","theta","logitPi"),nb.loglik=c("Y","mu","theta"))
compatible <- vapply(names(expected),function(k) {
    f <- ns[[k]]
    is.function(f) && identical(names(formals(f)),expected[[k]])
},logical(1))
if (version < "1.28.0" || !all(compatible)) {
    message("autozyme declined zinbwave ",version,
            if(version < "1.28.0") " (requires >= 1.28.0)" else
            paste(" due to incompatible signatures:",paste(names(expected)[!compatible],collapse=", ")))
} else {
original <- mget(names(expected)[1:6],ns)
portable <- function() !isNamespaceLoaded("autozyme") ||
    isTRUE(.az_truthy(Sys.getenv("AUTOZYME_DISABLE_NATIVE")))
threads <- function(bp) {
    n <- BiocParallel::bpnworkers(bp)
    cap <- suppressWarnings(as.integer(Sys.getenv("ZYME_THREADS")))
    if (!is.na(cap) && cap>0L) n <- min(n,cap)
    as.integer(max(1L,n))
}

# Keep the S4 boundary and trace-norm factorization in zinbwave. The native
# driver calls these closures once per block, never inside a regression.
solve_model <- function(m,Y,common,maxiter,tolerance,bp,zi) {
    storage.mode(Y) <- "double"
    yt <- t(Y)
    n <- nrow(Y)
    J <- ncol(Y)
    empty <- function(n) matrix(numeric(),n,0L)
    X <- ns$getX_mu(m)
    V <- ns$getV_mu(m)
    W <- ns$getW(m)
    k <- ncol(W)
    beta <- ns$getBeta_mu(m)
    alpha <- ns$getAlpha_mu(m)
    gamma <- ns$getGamma_mu(m)
    z <- ns$getZeta(m)
    eb <- ns$getEpsilon_beta_mu(m)
    ea <- ns$getEpsilon_alpha(m)
    eg <- ns$getEpsilon_gamma_mu(m)
    ew <- ns$getEpsilon_W(m)
    ez <- ns$getEpsilon_zeta(m)
    er <- c(eb,ea)
    el <- eg
    if (zi) {
        Xp <- ns$getX_pi(m)
        Vp <- ns$getV_pi(m)
        betap <- ns$getBeta_pi(m)
        alphap <- ns$getAlpha_pi(m)
        gammap <- ns$getGamma_pi(m)
        ebp <- ns$getEpsilon_beta_pi(m)
        egp <- ns$getEpsilon_gamma_pi(m)
        er <- c(er,ebp,ea)
        el <- c(el,egp)
    }
    el <- c(el,ew)
    cost <- function(e,x) sum(e*x^2)/2
    O_mu <- m@O_mu
    t_O_mu <- t(O_mu)
    O_pi <- if (zi) m@O_pi else O_mu
    t_O_pi <- if (zi) t(O_pi) else t_O_mu
    Xbeta <- X %*% beta
    tVgamma <- t(V %*% gamma)
    Xpbetap <- if (zi) Xp %*% betap else NULL
    tVpgammap <- if (zi) t(Vp %*% gammap) else NULL
    prepare <- function() {
        mu <- exp(Xbeta + tVgamma + W %*% alpha + O_mu)
        eta <- if(zi) Xpbetap + tVpgammap + W %*% alphap + O_pi else numeric()
        pen <- cost(ea,alpha)
        if(zi) pen <- pen+cost(ea,alphap)
        pen <- pen+cost(eb,beta)
        if(zi) pen <- pen+cost(ebp,betap)
        pen <- pen+cost(eg,gamma)
        if(zi) pen <- pen+cost(egp,gammap)
        pen <- pen+cost(ew,t(W))+ez*stats::var(z)/2
        list(y=Y,mu=mu,eta=eta,theta=exp(z),penalty=pen,epsilon=ez,common=common)
    }
    # Upstream multiplies each covariate row separately. For several
    # covariates a single GEMM can round differently from those GEMVs.
    project <- function(design,coef) {
        if (ncol(design)<=1L) return(t(design%*%coef))
        vapply(seq_len(nrow(design)),function(i)
            as.numeric(design[i,]%*%coef),numeric(ncol(coef)))
    }
    right <- function(disp) {
        z <<- disp
        off_mu <- if (ncol(V)<=1L) tVgamma + O_mu else project(V,gamma) + O_mu
        off_pi <- if (!zi) O_mu else if (ncol(Vp)<=1L) tVpgammap + O_pi else project(Vp,gammap) + O_pi
        list(y=Y,initial=if(zi) rbind(beta,alpha,betap,alphap) else rbind(beta,alpha),
             offset=off_mu,logit=off_pi,
             a=cbind(X,W),p=if(zi) cbind(Xp,W) else empty(n),b=empty(n),q=empty(n),
             z=z,eps=er,left=FALSE,zinb=zi)
    }
    rotate <- function() {
        if (!k) return()
        o <- ns$orthogonalizeTraceNorm(W,if(zi) cbind(alpha,alphap) else alpha,
                                       m@epsilon_W,m@epsilon_alpha)
        W <<- o$U
        alpha <<- o$V[,seq_len(J),drop=FALSE]
        if(zi) alphap <<- o$V[,J+seq_len(J),drop=FALSE]
    }
    left <- function(x) {
        beta <<- x[seq_along(eb),,drop=FALSE]
        alpha <<- x[length(eb)+seq_len(k),,drop=FALSE]
        Xbeta <<- X %*% beta
        if(zi) {
            betap <<- x[length(eb)+k+seq_along(ebp),,drop=FALSE]
            alphap <<- x[length(eb)+k+length(ebp)+seq_len(k),,drop=FALSE]
            Xpbetap <<- Xp %*% betap
        }
        rotate()
        list(y=yt,initial=if(zi) rbind(gamma,gammap,t(W)) else rbind(gamma,t(W)),
             offset=if(ncol(X)<=1L) t(Xbeta+O_mu) else project(X,beta)+t_O_mu,
             logit=if(!zi) yt else if(ncol(Xp)<=1L) t(Xpbetap+O_pi) else
                 project(Xp,betap)+t_O_pi,
             a=V,p=if(zi) Vp else empty(J),b=t(alpha),q=if(zi) t(alphap) else empty(J),
             z=z,eps=el,left=TRUE,zinb=zi)
    }
    finish <- function(x) {
        gamma <<- x[seq_along(eg),,drop=FALSE]
        tVgamma <<- t(V %*% gamma)
        if(zi) {
            gammap <<- x[length(eg)+seq_along(egp),,drop=FALSE]
            tVpgammap <<- t(Vp %*% gammap)
        }
        W <<- t(x[length(el)-k+seq_len(k),,drop=FALSE])
        rotate()
    }
    az_zinb_optimize(list(prepare=prepare,right=right,left=left,finish=finish,
                          iterations=maxiter,tolerance=tolerance),threads(bp))
    args <- list(X=m@X,V=m@V,O_mu=m@O_mu,which_X_mu=m@which_X_mu,which_V_mu=m@which_V_mu,
                 W=W,beta_mu=beta,gamma_mu=gamma,alpha_mu=alpha,zeta=z,
                 epsilon_beta_mu=m@epsilon_beta_mu,epsilon_gamma_mu=m@epsilon_gamma_mu,
                 epsilon_W=m@epsilon_W,epsilon_alpha=m@epsilon_alpha,epsilon_zeta=m@epsilon_zeta)
    if(zi) args <- c(args,list(O_pi=m@O_pi,which_X_pi=m@which_X_pi,which_V_pi=m@which_V_pi,
        beta_pi=betap,gamma_pi=gammap,alpha_pi=alphap,epsilon_beta_pi=m@epsilon_beta_pi,
        epsilon_gamma_pi=m@epsilon_gamma_pi,epsilon_min_logit=m@epsilon_min_logit))
    do.call(ns$zinbModel,args)
}

driver <- function(zi,upstream) {
    force(zi)
    force(upstream)
    function(m,Y,commondispersion=TRUE,maxiter=25,stop.epsilon=.0001,
             verbose=FALSE,BPPARAM=BiocParallel::bpparam()) {
        if (portable() || verbose || !is.matrix(Y) || any(!is.finite(Y)) ||
            any(Y<0 | Y!=floor(Y)) || maxiter<=0 ||
            (!ns$nFactors(m) && (!length(ns$getEpsilon_beta_mu(m)) ||
                                 !length(ns$getEpsilon_gamma_mu(m)))) || min(dim(Y))<2L)
            return(upstream(m,Y,commondispersion,maxiter,stop.epsilon,verbose,BPPARAM))
        solve_model(m,Y,commondispersion,maxiter,stop.epsilon,BPPARAM,zi)
    }
}
disp <- function(J,mu,logitPi,epsilon,Y,commondispersion=TRUE,BPPARAM=BiocParallel::bpparam()) {
    if(portable() || !is.matrix(Y) || ncol(Y)!=J || any(Y<0 | Y!=floor(Y)))
        return(original$zinbOptimizeDispersion(J,mu,logitPi,epsilon,Y,commondispersion,BPPARAM))
    az_zinb_optimize(list(y=Y,mu=mu,eta=logitPi,epsilon=epsilon,common=commondispersion),threads(BPPARAM))
}
nbdisp <- function(J,mu,epsilon,Y,commondispersion=TRUE,BPPARAM=BiocParallel::bpparam()) {
    if(portable() || !is.matrix(Y) || ncol(Y)!=J || any(Y<0 | Y!=floor(Y)))
        return(original$nbOptimizeDispersion(J,mu,epsilon,Y,commondispersion,BPPARAM))
    az_zinb_optimize(list(y=Y,mu=mu,eta=numeric(),epsilon=epsilon,common=commondispersion),threads(BPPARAM))
}

init_driver <- function(zi,upstream) {
    force(zi)
    force(upstream)
    function(m,Y,nb.repeat=2,it.max=100,BPPARAM=BiocParallel::bpparam()) {
        if (portable() || !is.matrix(Y) || any(!is.finite(Y)) ||
            any(Y<0 | Y!=floor(Y)) || nb.repeat<=0 || min(dim(Y))<2L)
            return(upstream(m,Y,nb.repeat,it.max,BPPARAM))
        n <- NROW(Y)
        J <- NCOL(Y)
        if (n != ns$nSamples(m)) stop("Y needs to have ",ns$nSamples(m)," rows (genes)")
        if (J != ns$nFeatures(m)) stop("Y needs to have ",ns$nFeatures(m)," columns (samples)")
        P <- Y > 0
        if (any(rowSums(P) == 0)) stop("Sample ",which(rowSums(P) == 0)[1]," has only 0 counts!")
        if (any(colSums(P) == 0)) stop("Gene ",which(colSums(P) == 0)[1]," has only 0 counts!")
        w <- threads(BPPARAM)
        no_off <- matrix(numeric(),0L,0L)
        if (zi) {
            L <- matrix(NA_real_,nrow=n,ncol=J)
            L[P] <- log(Y[P]) - m@O_mu[P]
            Z <- 1.0 - P
            storage.mode(Z) <- "double"
        } else {
            L <- log1p(Y) - m@O_mu
        }
        X_mu <- ns$getX_mu(m)
        V_mu <- ns$getV_mu(m)
        storage.mode(X_mu) <- "double"
        storage.mode(V_mu) <- "double"
        eb <- as.numeric(ns$getEpsilon_beta_mu(m))
        eg <- as.numeric(ns$getEpsilon_gamma_mu(m))
        beta_mu <- ns$getBeta_mu(m)
        gamma_mu <- ns$getGamma_mu(m)
        storage.mode(beta_mu) <- "double"
        storage.mode(gamma_mu) <- "double"
        iter <- 0
        while (iter < nb.repeat) {
            if (NCOL(V_mu) == 0L) {
                iter <- nb.repeat
            } else {
                Xbeta_mu <- X_mu %*% beta_mu
                gamma_mu <- az_zinb_optimize(list(
                    ridge=TRUE,x=V_mu,y=t(L - Xbeta_mu),initial=gamma_mu,
                    offset=no_off,eps=rep_len(eg,NCOL(V_mu)),binom=FALSE,masked=zi),w)
            }
            if (NCOL(X_mu) == 0L) {
                iter <- nb.repeat
            } else {
                tVgamma_mu <- t(V_mu %*% gamma_mu)
                beta_mu <- az_zinb_optimize(list(
                    ridge=TRUE,x=X_mu,y=L - tVgamma_mu,initial=beta_mu,
                    offset=no_off,eps=rep_len(eb,NCOL(X_mu)),binom=FALSE,masked=zi),w)
            }
            iter <- iter + 1
        }
        K <- ns$nFactors(m)
        if (K > 0L) {
            D <- L - X_mu %*% beta_mu - t(V_mu %*% gamma_mu)
            lambda <- sqrt(ns$getEpsilon_W(m) * ns$getEpsilon_alpha(m))[1]
            if (zi) {
                R <- softImpute::softImpute(D,lambda=lambda,rank.max=K,maxit=it.max)
                while (length(R$d) < K | any(R$d == 0)) {
                    lambda <- lambda / 2
                    R <- softImpute::softImpute(D,lambda=lambda,rank.max=K,maxit=it.max)
                }
                W <- (ns$getEpsilon_alpha(m)/ns$getEpsilon_W(m))[1]^(1/4) *
                    R$u %*% diag(sqrt(R$d),nrow=length(R$d))
                alpha_mu <- (ns$getEpsilon_W(m)/ns$getEpsilon_alpha(m))[1]^(1/4) *
                    diag(sqrt(R$d),nrow=length(R$d)) %*% t(R$v)
            } else {
                R <- svd(D,nu=K,nv=K)
                W <- (ns$getEpsilon_alpha(m)/ns$getEpsilon_W(m))[1]^(1/4) *
                    R$u %*% diag(sqrt(R$d[1:K]),nrow=length(R$d[1:K]))
                alpha_mu <- (ns$getEpsilon_W(m)/ns$getEpsilon_alpha(m))[1]^(1/4) *
                    diag(sqrt(R$d[1:K]),nrow=length(R$d[1:K])) %*% t(R$v)
            }
        } else {
            W <- ns$getW(m)
            alpha_mu <- ns$getAlpha_mu(m)
        }
        if (zi) {
            X_pi <- ns$getX_pi(m)
            V_pi <- ns$getV_pi(m)
            storage.mode(X_pi) <- "double"
            storage.mode(V_pi) <- "double"
            ebp <- as.numeric(ns$getEpsilon_beta_pi(m))
            egp <- as.numeric(ns$getEpsilon_gamma_pi(m))
            ea <- as.numeric(ns$getEpsilon_alpha(m))
            beta_pi <- ns$getBeta_pi(m)
            gamma_pi <- ns$getGamma_pi(m)
            alpha_pi <- ns$getAlpha_pi(m)
            storage.mode(beta_pi) <- "double"
            storage.mode(gamma_pi) <- "double"
            storage.mode(alpha_pi) <- "double"
            Zt <- t(Z)
            XW <- cbind(X_pi,W)
            storage.mode(XW) <- "double"
            eps_xw <- c(ebp,ea)
            zero_xw <- matrix(0.0,NCOL(XW),J)
            iter <- 0
            while (iter < nb.repeat) {
                if (NCOL(V_pi) == 0L) {
                    iter <- nb.repeat
                } else {
                    off <- X_pi %*% beta_pi + W %*% alpha_pi
                    gamma_pi <- az_zinb_optimize(list(
                        ridge=TRUE,x=V_pi,y=Zt,initial=gamma_pi,
                        offset=t(off),eps=rep_len(egp,NCOL(V_pi)),binom=TRUE,masked=FALSE),w)
                }
                if (NCOL(X_pi) + K == 0L) {
                    iter <- nb.repeat
                } else {
                    tVgamma_pi <- t(V_pi %*% gamma_pi)
                    s <- az_zinb_optimize(list(
                        ridge=TRUE,x=XW,y=Z,initial=zero_xw,
                        offset=tVgamma_pi,eps=rep_len(eps_xw,NCOL(XW)),binom=TRUE,masked=FALSE),w)
                    if (NCOL(X_pi) > 0L) beta_pi <- s[1:NCOL(X_pi),,drop=FALSE]
                    if (K > 0L) alpha_pi <- s[(NCOL(X_pi)+1L):(NCOL(X_pi)+K),,drop=FALSE]
                }
                iter <- iter + 1
            }
            zeta <- rep(0,J)
            return(ns$zinbModel(X=m@X,V=m@V,O_mu=m@O_mu,O_pi=m@O_pi,
                which_X_mu=m@which_X_mu,which_X_pi=m@which_X_pi,
                which_V_mu=m@which_V_mu,which_V_pi=m@which_V_pi,
                W=W,beta_mu=beta_mu,beta_pi=beta_pi,gamma_mu=gamma_mu,
                gamma_pi=gamma_pi,alpha_mu=alpha_mu,alpha_pi=alpha_pi,
                zeta=zeta,epsilon_beta_mu=m@epsilon_beta_mu,epsilon_gamma_mu=m@epsilon_gamma_mu,
                epsilon_beta_pi=m@epsilon_beta_pi,epsilon_gamma_pi=m@epsilon_gamma_pi,
                epsilon_W=m@epsilon_W,epsilon_alpha=m@epsilon_alpha,
                epsilon_zeta=m@epsilon_zeta,epsilon_min_logit=m@epsilon_min_logit))
        }
        zeta <- rep(0,J)
        ns$zinbModel(X=m@X,V=m@V,O_mu=m@O_mu,
            which_X_mu=m@which_X_mu,which_V_mu=m@which_V_mu,
            W=W,beta_mu=beta_mu,gamma_mu=gamma_mu,alpha_mu=alpha_mu,
            zeta=zeta,epsilon_beta_mu=m@epsilon_beta_mu,epsilon_gamma_mu=m@epsilon_gamma_mu,
            epsilon_W=m@epsilon_W,epsilon_alpha=m@epsilon_alpha,epsilon_zeta=m@epsilon_zeta)
    }
}

smoke_load <- function(task_dir,tier) {
    cfg <- yaml::read_yaml(file.path(task_dir,"task.yaml"))
    entry <- Filter(function(x) identical(x$tier,tier),cfg$datasets)[[1L]]
    y <- as.matrix(read.delim(resolve_dataset_path(task_dir,entry$path),header=FALSE))
    dimnames(y) <- list(paste0("gene",seq_len(nrow(y))),paste0("cell",seq_len(ncol(y))))
    n <- as.integer(Sys.getenv("ZYME_THREADS",as.character(1L)))
    seed <- as.integer(Sys.getenv("ZYME_RANDOM_SEED","42"))
    bp <- if(n==1L) BiocParallel::SerialParam(RNGseed=seed) else
        BiocParallel::MulticoreParam(n,RNGseed=seed)
    set.seed(seed)
    list(y=y,bp=bp)
}

register_patch(
    name="zinbwave", upstream="zinbwave",
    targets=list(zinbOptimize=driver(TRUE,original$zinbOptimize),
                 nbOptimize=driver(FALSE,original$nbOptimize),
                 zinbOptimizeDispersion=disp,nbOptimizeDispersion=nbdisp,
                 zinbInitialize=init_driver(TRUE,original$zinbInitialize),
                 nbInitialize=init_driver(FALSE,original$nbInitialize)),
    smoke=list(load=smoke_load,
        call=function(inputs) list(model=zinbwave::zinbFit(inputs$y,K=2,epsilon=1e3,BPPARAM=inputs$bp),Y=inputs$y),
        save=function(res,dir,tier="small",...) saveRDS(res,file.path(dir,"result.rds"))),
    tested_against="zinbwave 1.28.0",
    tested_upstream_versions=list(zinbwave=c("1.28.0","1.32.0"))
)
}
}
